class Solution:
    def maxConsecutiveAnswers(self, answerKey, k):
        left = count = 0
        for right, x in enumerate(answerKey):
            count += x == "T"
            if min(count, right - left + 1 - count) > k:
                count -= answerKey[left] == "T"
                left += 1
        return len(answerKey) - left
