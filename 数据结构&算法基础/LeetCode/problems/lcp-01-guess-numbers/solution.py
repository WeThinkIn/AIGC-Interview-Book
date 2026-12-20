class Solution:
    def game(self, guess, answer):
        return sum(x == y for x, y in zip(guess, answer))
