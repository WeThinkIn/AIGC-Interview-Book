class Solution {
public:
    Node* copyRandomList(Node* head) {
        if (!head) return nullptr;
        unordered_map<Node*, Node*> copy;
        copy.emplace(nullptr, nullptr);
        for (Node* p = head; p; p = p->next)
            copy.emplace(p, new Node(p->val));
        for (Node* p = head; p; p = p->next) {
            Node* q = copy.at(p);
            q->next = copy.at(p->next);
            q->random = copy.at(p->random);
        }
        return copy.at(head);
    }
};
