from bisect import bisect_right


class Solution:
    def numSmallerByFrequency(self, queries, words):
        def freq(w):
            return w.count(min(w))

        values = sorted(map(freq, words))
        return [len(values) - bisect_right(values, freq(q)) for q in queries]
