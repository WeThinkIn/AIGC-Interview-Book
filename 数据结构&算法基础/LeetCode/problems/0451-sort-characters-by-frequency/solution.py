from collections import Counter


class Solution:
    def frequencySort(self, s):
        return "".join(ch * freq for ch, freq in Counter(s).most_common())
