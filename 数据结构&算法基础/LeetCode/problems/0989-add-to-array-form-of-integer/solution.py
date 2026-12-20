class Solution:
    def addToArrayForm(self, num, k):
        i = len(num) - 1
        while i >= 0 and k:
            k, num[i] = divmod(k + num[i], 10)
            i -= 1
        if not k:
            return num
        head = []
        while k:
            k, d = divmod(k, 10)
            head.append(d)
        head.reverse()
        head.extend(num)
        return head
