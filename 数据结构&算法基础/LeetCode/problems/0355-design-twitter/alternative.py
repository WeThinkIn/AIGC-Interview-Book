from collections import defaultdict


class Twitter:
    def __init__(self):
        self.following = defaultdict(set)
        self.recent = defaultdict(list)
        self.clock = 0

    def postTweet(self, userId, tweetId):
        self.clock += 1
        posts = self.recent[userId]
        posts.append((self.clock, tweetId))
        if len(posts) > 10:
            posts.pop(0)

    def getNewsFeed(self, userId):
        feed = self.recent[userId].copy()
        posts = self.recent
        for user in self.following[userId]:
            if user in posts:
                feed.extend(posts[user])
        feed.sort(reverse=True)
        return [item for _, item in feed[:10]]

    def follow(self, followerId, followeeId):
        if followerId != followeeId:
            self.following[followerId].add(followeeId)

    def unfollow(self, followerId, followeeId):
        self.following[followerId].discard(followeeId)
