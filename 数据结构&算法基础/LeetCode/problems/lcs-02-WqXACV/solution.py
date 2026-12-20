from collections import Counter


class Solution:
    def halfQuestions(self, questions):
        need = len(questions) // 2
        for kinds, count in enumerate(
            sorted(Counter(questions).values(), reverse=True), 1
        ):
            need -= count
            if need <= 0:
                return kinds
