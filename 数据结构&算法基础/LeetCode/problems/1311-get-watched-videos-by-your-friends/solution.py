from collections import Counter


class Solution:
    def watchedVideosByFriends(self, watchedVideos, friends, id, level):
        seen = {id}
        layer = {id}
        for _ in range(level):
            layer = {j for i in layer for j in friends[i]} - seen
            seen.update(layer)
            if not layer:
                return []
        freq = Counter(v for i in layer for v in watchedVideos[i])
        return sorted(freq, key=lambda v: (freq[v], v))
