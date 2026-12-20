class Solution:
    def decorateRecord(self, root):
        if root is None:
            return []
        queue = [root]
        for node in queue:
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        for i in range(len(queue)):
            queue[i] = queue[i].val
        return queue
