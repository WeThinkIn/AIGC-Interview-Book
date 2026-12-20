class Solution:
    def getWordsInLongestSubsequence(self, words, groups):
        best = {}
        length = [1] * len(words)
        parent = [-1] * len(words)
        for i, w in enumerate(words):
            keys = [w[:p] + "*" + w[p + 1 :] for p in range(len(w))]
            for key in keys:
                for j in best.get(key, ()):
                    if groups[j] != groups[i] and length[j] + 1 > length[i]:
                        length[i] = length[j] + 1
                        parent[i] = j
            for key in keys:
                options = [j for j in best.get(key, ()) if groups[j] != groups[i]]
                same = next((j for j in best.get(key, ()) if groups[j] == groups[i]), i)
                options.append(i if length[i] > length[same] else same)
                options.sort(key=length.__getitem__, reverse=True)
                best[key] = options[:2]
        last = max(range(len(words)), key=length.__getitem__)
        out = []
        while last >= 0:
            out.append(words[last])
            last = parent[last]
        return out[::-1]
