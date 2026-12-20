class Solution:
    def isSubtree(self, root, subRoot):
        def tokens(node):
            stack = [node]
            while stack:
                p = stack.pop()
                if p is None:
                    yield None
                else:
                    yield p.val
                    stack.append(p.right)
                    stack.append(p.left)

        pattern = list(tokens(subRoot))
        failure = [0] * len(pattern)
        j = 0
        for i in range(1, len(pattern)):
            while j and pattern[i] != pattern[j]:
                j = failure[j - 1]
            if pattern[i] == pattern[j]:
                j += 1
            failure[i] = j
        j = 0
        for value in tokens(root):
            while j and value != pattern[j]:
                j = failure[j - 1]
            if value == pattern[j]:
                j += 1
                if j == len(pattern):
                    return True
        return False
