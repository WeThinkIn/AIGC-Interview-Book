class Solution {
public:
    Node* cloneGraph(Node* node) {
        if (!node) return nullptr;
        unordered_map<Node*, Node*> copy{{node, new Node(node->val)}};
        queue<Node*> q;
        q.push(node);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            auto clone = copy.at(p);
            for (auto c : p->neighbors) {
                if (!copy.count(c)) {
                    copy[c] = new Node(c->val);
                    q.push(c);
                }
                clone->neighbors.push_back(copy.at(c));
            }
        }
        return copy.at(node);
    }
};
