class Solution:
    def distributeCoins(self, root):
        moves = 0

        def balance(p):
            nonlocal moves
            if not p:
                return 0
            a, b = balance(p.left), balance(p.right)
            moves += abs(a) + abs(b)
            return a + b + p.val - 1

        balance(root)
        return moves
