from itertools import chain


class Solution:
    def validateBinaryTreeNodes(self, n, leftChild, rightChild):
        has_parent = bytearray(n)
        for v in chain(leftChild, rightChild):
            if v != -1:
                if has_parent[v]:
                    return False
                has_parent[v] = 1
        if has_parent.count(0) != 1:
            return False
        todo = [has_parent.index(0)]
        for i in todo:
            if leftChild[i] != -1:
                todo.append(leftChild[i])
            if rightChild[i] != -1:
                todo.append(rightChild[i])
        return len(todo) == n
