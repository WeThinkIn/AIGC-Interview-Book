class Solution:
    def copyRandomList(self, head):
        copies = {None: None}
        node = head
        while node:
            copies[node] = Node(node.val)
            node = node.next
        node = head
        while node:
            replica = copies[node]
            replica.next = copies[node.next]
            replica.random = copies[node.random]
            node = node.next
        return copies[head]
