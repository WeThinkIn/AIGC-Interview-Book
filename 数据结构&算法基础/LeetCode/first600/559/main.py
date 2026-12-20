class Solution:
    def maxDepth(self, root):
        if not root:
            return 0
        stack = [(root, 1)]
        height = 0
        while stack:
            node, depth = stack.pop()
            if depth > height:
                height = depth
            node_depth = depth + 1
            stack.extend((v, node_depth) for v in node.children)
        return height
