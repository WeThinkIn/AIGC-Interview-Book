class Solution:
    def buildArray(self, target, n):
        answer = []
        next_value = 1
        for x in target:
            while next_value < x:
                answer.extend(("Push", "Pop"))
                next_value += 1
            answer.append("Push")
            next_value += 1
        return answer
