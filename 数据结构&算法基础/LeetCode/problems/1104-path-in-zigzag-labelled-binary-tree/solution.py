class Solution:
    def pathInZigZagTree(self, label):
        path = []
        while label:
            path.append(label)
            lo = 1 << (label.bit_length() - 1)
            label = (3 * lo - 1 - label) // 2
        return path[::-1]
