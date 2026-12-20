class Solution:
    def minCameraCover(self, root):
        stack = [(root, False)]
        state = {None: 1}
        count = 0
        while stack:
            p, done = stack.pop()
            if not done:
                stack.append((p, True))
                if p.right:
                    stack.append((p.right, False))
                if p.left:
                    stack.append((p.left, False))
            else:
                l = state.pop(p.left) if p.left else 1
                r = state.pop(p.right) if p.right else 1
                if l == 0 or r == 0:
                    count += 1
                    state[p] = 2
                elif l == 2 or r == 2:
                    state[p] = 1
                else:
                    state[p] = 0
        return count + (state[root] == 0)
