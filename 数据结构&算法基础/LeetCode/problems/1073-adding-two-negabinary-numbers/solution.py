class Solution:
    def addNegabinary(self, arr1, arr2):
        i, j = len(arr1) - 1, len(arr2) - 1
        carry = 0
        ans = []
        while i >= 0 or j >= 0 or carry:
            if i >= 0:
                carry += arr1[i]
                i -= 1
            if j >= 0:
                carry += arr2[j]
                j -= 1
            digit = carry & 1
            ans.append(digit)
            carry = (carry - digit) // -2
        while len(ans) > 1 and ans[-1] == 0:
            ans.pop()
        ans.reverse()
        return ans
