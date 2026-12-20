class Solution:
    def countOperations(self, num1, num2):
        steps = 0
        while num1 and num2:
            if num1 < num2:
                num1, num2 = num2, num1
            q, num1 = divmod(num1, num2)
            steps += q
        return steps
