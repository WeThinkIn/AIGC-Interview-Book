class Solution:
    def minOperations(self, boxes):
        count = boxes.count("1")
        cost = sum(i for i, c in enumerate(boxes) if c == "1")
        ans = []
        left = 0
        for c in boxes:
            ans.append(cost)
            left += c == "1"
            cost += 2 * left - count
        return ans
