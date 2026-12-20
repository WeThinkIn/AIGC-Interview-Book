class Solution:
    def generateParenthesis(self, n: int):
        path, result = [], []

        def visit(opens, closes):
            if closes == n:
                result.append("".join(path))
                return
            if opens < n:
                path.append("(")
                visit(opens + 1, closes)
                path.pop()
            if closes < opens:
                path.append(")")
                visit(opens, closes + 1)
                path.pop()

        visit(0, 0)
        return result
