from collections import defaultdict, deque
from heapq import heapify, heappop, heappush


class Twitter:
    def __init__(self):
        self.clock = 0
        self.posts = defaultdict(lambda: deque(maxlen=10))
        self.follows = defaultdict(set)

    def postTweet(self, userId, tweetId):
        self.clock -= 1
        self.posts[userId].append((self.clock, tweetId))

    def getNewsFeed(self, userId):
        posts = self.posts
        heap = [
            (posts[u][-1][0], u, len(posts[u]) - 1)
            for u in self.follows[userId] | {userId}
            if u in posts
        ]
        heapify(heap)
        result = []
        while heap and len(result) < 10:
            stamp, u, i = heappop(heap)
            records = posts[u]
            result.append(records[i][1])
            if i:
                heappush(heap, (records[i - 1][0], u, i - 1))
        return result

    def follow(self, followerId, followeeId):
        self.follows[followerId].add(followeeId)

    def unfollow(self, followerId, followeeId):
        self.follows[followerId].discard(followeeId)
