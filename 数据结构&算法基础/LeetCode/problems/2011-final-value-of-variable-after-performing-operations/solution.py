class Solution:
    def finalValueAfterOperations(self, operations):
        return 2 * sum(x[1] == "+" for x in operations) - len(operations)
