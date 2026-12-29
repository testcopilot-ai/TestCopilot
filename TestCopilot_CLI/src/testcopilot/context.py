"""Manuscript-aligned S-CGF deployment implementation.

The legacy isolation experiment instead scores the cues directly. This
implementation explicitly generates g_t, evaluates g_t, and NLI-prunes cues.
"""
from .protocol.generation import Generator, bm25_scores, strings, PROMPTS, FIELDS
from .protocol.refinement import ModelError

PROMPTS.update({
    "context_output": "Generate a short requirement-grounded behavioral analysis using the current analogous cues. Cues are heuristic; the original requirement and method signature are authoritative. Return JSON with a single nonempty string field output.",
    "context_output_critic": "Evaluate the generated behavioral analysis against the original requirement and signature. Identify unsupported or contradictory assumptions. Return JSON with score (number 0 through 1) and feedback (diagnostic string).",
    "context_rewrite": "Rewrite the search query to broaden the perspective for analogous functional scenarios. Preserve the original requirement and method signature; do not invent requirements. Return JSON with a single nonempty string field query.",
    "context_regenerate": "Generate analogous contextual cues for the rewritten search query, grounded in the original requirement and signature. They are not behavioral specifications. Return JSON with an array cues containing the requested count of strings."
})
FIELDS.update({
    "context_output": {"r", "m", "cues"},
    "context_output_critic": {"r", "m", "output"},
    "context_rewrite": {"r", "m"},
    "context_regenerate": {"r", "m", "query", "count"}
})

class SCGF(Generator):
    def __init__(self, args, send, log, embed=None, nli=None):
        super().__init__(args, send, log)
        self.embed, self.nli = embed, nli
        self._classifier = None

    def semantic(self, query, cues):
        if self.embed is None:
            from sentence_transformers import SentenceTransformer
            self.embed = SentenceTransformer(self.args.embedding_model)
        v = self.embed.encode([query]+cues, normalize_embeddings=True)
        return [float(v[0] @ x) for x in v[1:]]

    def contradictions(self, cues, feedback):
        if not cues:
            return []
        if self.nli is not None:
            return self.nli(cues, feedback)
        if self._classifier is None:
            from transformers import pipeline
            self._classifier = pipeline("text-classification", model=self.args.nli_model, device=self.args.nli_device)
        # The model's named labels, not a guessed numeric class index.
        pred = self._classifier([{"text": v, "text_pair": feedback} for v in cues], truncation=True)
        labels = [p["label"].lower() for p in pred]
        if any(x not in {"contradiction", "entailment", "neutral"} for x in labels):
            raise ModelError("NLI checkpoint must expose contradiction/entailment/neutral labels")
        return [x == "contradiction" for x in labels]

    def synthesize(self, task):
        if self.args.context_mode == "pilot":
            # Preserve the supplementary experiment's original path, when explicitly selected.
            original_mode = self.args.context_mode
            self.args.context_mode = "embedding"
            try:
                return super().synthesize(task)
            finally:
                self.args.context_mode = original_mode
        k = task["Dataset_ID"]
        base = {"r": task["Functional_Requirement"], "m": task["Method_Signature"]}
        query = base["r"]+"\n"+base["m"]
        def pick(q, cues):
            lex = bm25_scores(q, cues)
            sem = self.semantic(q, cues)
            order = sorted(range(len(cues)), key=lambda i: (-(self.args.alpha*lex[i]+(1-self.args.alpha)*sem[i]), i))
            return [cues[i] for i in order[:self.args.context_top_k]]
        def nonempty(obj, key):
            v = obj.get(key)
            if not isinstance(v,str) or not v.strip():
                raise ModelError("Invalid S-CGF "+key)
            return v
        def generated(current):
            return nonempty(self.ask("context_output", k, dict(base,cues=current)), "output")
        initial = strings(self.ask("context_candidates",k,dict(base,count=self.args.context_candidates)),"cues")
        current = pick(query,initial)
        g = generated(current)
        history = []
        for t in range(1,self.args.context_iterations+1):
            critique = self.ask("context_output_critic",k,dict(base,output=g))
            score, feedback = critique.get("score"), critique.get("feedback")
            if type(score) not in (int,float) or not 0 <= score <= 1 or not isinstance(feedback,str):
                raise ModelError("Invalid S-CGF critic result")
            event = {"iteration":t,"context_before":list(current),"generated_output":g,"score":score,"feedback":feedback}
            history.append(event)
            if score > self.args.theta_ctx:
                event["action"]="threshold_exceeded"
                break
            if not feedback.strip():
                raise ModelError("Critic must provide feedback below or at threshold")
            flags = self.contradictions(current,feedback)
            if len(flags) != len(current):
                raise ModelError("Invalid NLI output length")
            current = [x for x,flag in zip(current,flags) if not flag]
            event["removed"] = sum(flags)
            if not current:
                newq = nonempty(self.ask("context_rewrite",k,base),"query")
                event["rewritten_query"]=newq
                current = pick(newq,strings(self.ask("context_regenerate",k,dict(base,query=newq,count=self.args.context_candidates)),"cues"))
            # Original query is always used for output generation, even after rewriting.
            g = generated(current)
            event["context_after"]=list(current)
        return current,history
