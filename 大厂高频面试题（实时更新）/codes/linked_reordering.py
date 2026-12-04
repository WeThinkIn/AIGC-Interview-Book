"""In-place node-preserving reordering of finite acyclic singly linked lists."""

from collections_algorithms import ListNode, reverse_list


def reorder_list(head: ListNode | None) -> None:
    """Change L0,L1,...,Ln into L0,Ln,L1,Ln-1,... in O(n) time/O(1) space."""
    if head is None or head.next is None:
        return

    slow = fast = head
    while fast.next is not None and fast.next.next is not None:
        assert slow.next is not None
        slow = slow.next
        fast = fast.next.next

    second = slow.next
    slow.next = None
    second = reverse_list(second)
    first = head
    while second is not None:
        next_first, next_second = first.next, second.next
        first.next = second
        second.next = next_first
        second = next_second
        if second is not None:
            assert next_first is not None
            first = next_first
