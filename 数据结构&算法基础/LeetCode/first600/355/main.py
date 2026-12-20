from collections import defaultdict, deque
from heapq import merge
from itertools import islice


class Twitter:
    def __init__(self):
        self.follows = defaultdict(set)
        self.posts = defaultdict(lambda: deque(maxlen=10))
        self.clock = 0

    def postTweet(self, userId, tweetId):
        self.clock += 1
        self.posts[userId].appendleft((self.clock, tweetId))

    def getNewsFeed(self, userId):
        users = self.follows[userId] | {userId}
        rows = merge(*(self.posts[x] for x in users if x in self.posts), reverse=True)
        return [msg for _, msg in islice(rows, 10)]

    def follow(self, followerId, followeeId):
        self.follows[followerId].add(followeeId)

    def unfollow(self, followerId, followeeId):
        self.follows[followerId].discard(followeeId)
