import pytest
from datetime import datetime, timedelta
from django.utils import timezone
from django.test import TestCase
from django.contrib.auth.models import User
from myapp.models import Post, Comment, Like, Notification
from myapp.views import create_post, delete_post, get_feed, send_friend_request, accept_friend_request

class TestPostCreation(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='testuser', password='12345')
        self.client.login(username='testuser', password='12345')

    def test_create_post_with_empty_content(self):
        with pytest.raises(ValueError):
            create_post(self.user, '')

    def test_create_post_with_valid_content(self):
        post = create_post(self.user, 'Hello World')
        assert post.content == 'Hello World'
        assert post.author == self.user
        assert post.created_at is not None

    def test_delete_post_by_author(self):
        post = create_post(self.user, 'Test post')
        result = delete_post(self.user, post.id)
        assert result is True
        with pytest.raises(Post.DoesNotExist):
            Post.objects.get(id=post.id)

    def test_delete_post_by_non_author(self):
        other_user = User.objects.create_user(username='other', password='12345')
        post = create_post(self.user, 'Test post')
        with pytest.raises(PermissionError):
            delete_post(other_user, post.id)

    def test_get_feed_returns_recent_posts(self):
        old_post = create_post(self.user, 'Old post')
        old_post.created_at = timezone.now() - timedelta(days=2)
        old_post.save()
        new_post = create_post(self.user, 'New post')
        feed = get_feed(self.user)
        assert list(feed) == [new_post, old_post]

    def test_get_feed_excludes_blocked_users(self):
        blocked_user = User.objects.create_user(username='blocked', password='12345')
        self.user.profile.blocked_users.add(blocked_user)
        create_post(blocked_user, 'Blocked post')
        feed = get_feed(self.user)
        assert len(feed) == 0

    def test_send_friend_request_creates_notification(self):
        other_user = User.objects.create_user(username='friend', password='12345')
        send_friend_request(self.user, other_user)
        notification = Notification.objects.get(recipient=other_user)
        assert notification.type == 'friend_request'
        assert notification.sender == self.user

    def test_accept_friend_request_creates_friendship(self):
        other_user = User.objects.create_user(username='friend2', password='12345')
        send_friend_request(self.user, other_user)
        accept_friend_request(other_user, self.user)
        assert self.user.profile.friends.filter(id=other_user.id).exists()
        assert other_user.profile.friends.filter(id=self.user.id).exists()

    def test_comment_on_post_creates_notification(self):
        post = create_post(self.user, 'Test post')
        comment = Comment.objects.create(post=post, author=self.user, content='Nice post')
        notification = Notification.objects.get(recipient=self.user)
        assert notification.type == 'comment'
        assert notification.post == post

    def test_like_post_creates_notification(self):
        post = create_post(self.user, 'Test post')
        like = Like.objects.create(post=post, user=self.user)
        notification = Notification.objects.get(recipient=self.user)
        assert notification.type == 'like'
        assert notification.post == post

    def test_duplicate_like_does_not_create_notification(self):
        post = create_post(self.user, 'Test post')
        Like.objects.create(post=post, user=self.user)
        with pytest.raises(IntegrityError):
            Like.objects.create(post=post, user=self.user)
        assert Notification.objects.count() == 1
