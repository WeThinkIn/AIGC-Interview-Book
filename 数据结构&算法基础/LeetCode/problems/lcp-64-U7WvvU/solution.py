class Solution:
    def closeLampInTree(self, root):
        todo = [(root, False)]
        done = []
        while todo:
            node, ready = todo.pop()
            if node is None:
                done.append((0, 0, 0, 0))
            elif not ready:
                todo.extend(((node, True), (node.right, False), (node.left, False)))
            else:
                right = done.pop()
                left = done.pop()
                sums = [x + y for x, y in zip(left, right)]
                dp = []
                for flip in (0, 1):
                    for extra in (0, 1):
                        lit = node.val ^ flip ^ extra
                        v = flip * 2
                        dp.append(
                            min(
                                sums[v] + lit,
                                sums[v + 1] + 2 - lit,
                                sums[v ^ 2] + 2 - lit,
                                sums[(v ^ 2) + 1] + 2 + lit,
                            )
                        )
                done.append(dp)
        return done[0][0]
