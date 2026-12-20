class Solution {
public:
    Node* flatten(Node* head) {
        for (Node* p = head; p != nullptr; p = p->next) {
            if (p->child == nullptr) continue;
            Node* first = p->child;
            Node* last = first;
            while (last->next != nullptr)
                last = last->next;
            last->next = p->next;
            if (p->next != nullptr) p->next->prev = last;
            first->prev = p;
            p->next = first;
            p->child = nullptr;
        }
        return head;
    }
};
