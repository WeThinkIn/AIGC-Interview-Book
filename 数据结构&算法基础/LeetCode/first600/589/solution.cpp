class Solution {
public:
    vector<int> preorder(Node* root) {
        vector<int> ans;
        if (!root) return ans;
        vector<Node*> st{root};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            ans.push_back(p->val);
            for (auto i = p->children.rbegin(); i != p->children.rend(); i++)
                st.push_back(*i);
        }
        return ans;
    }
};
