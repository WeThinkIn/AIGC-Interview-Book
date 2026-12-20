class Solution:
    def str2tree(self, s):
        if not s:
            return None
        stack = []
        i = 0
        while i < len(s):
            if s[i] == "(":
                if s[i + 1] == ")":
                    stack[-1][1] += 1
                    i += 2
                else:
                    i += 1
            elif s[i] == ")":
                stack.pop()
                i += 1
            else:
                j = i + 1
                while j < len(s) and s[j].isdigit():
                    j += 1
                node = TreeNode(int(s[i:j]))
                if stack:
                    parent, count = stack[-1]
                    if count == 0:
                        parent.left = node
                    else:
                        parent.right = node
                    stack[-1][1] += 1
                stack.append([node, 0])
                i = j
        return stack[0][0]
