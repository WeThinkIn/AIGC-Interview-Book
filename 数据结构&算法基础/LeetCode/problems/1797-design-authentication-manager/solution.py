from collections import OrderedDict


class AuthenticationManager:
    def __init__(self, timeToLive):
        self.ttl = timeToLive
        self.deadlines = OrderedDict()

    def _prune(self, now):
        while self.deadlines and next(iter(self.deadlines.values())) <= now:
            self.deadlines.popitem(last=False)

    def generate(self, tokenId, currentTime):
        self._prune(currentTime)
        self.deadlines[tokenId] = currentTime + self.ttl

    def renew(self, tokenId, currentTime):
        self._prune(currentTime)
        if tokenId in self.deadlines:
            self.deadlines[tokenId] = currentTime + self.ttl
            self.deadlines.move_to_end(tokenId)

    def countUnexpiredTokens(self, currentTime):
        self._prune(currentTime)
        return len(self.deadlines)
