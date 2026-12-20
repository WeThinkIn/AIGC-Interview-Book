// Standalone support types and JSON output for the local exercises.
#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stack>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;
struct ListNode {
    int val;
    ListNode* next;
    ListNode(int v = 0, ListNode* p = nullptr) : val(v), next(p) {}
};
struct TreeNode {
    int val;
    TreeNode *left, *right;
    TreeNode(int v = 0, TreeNode* l = nullptr, TreeNode* r = nullptr)
        : val(v), left(l), right(r) {}
};
struct Node {
    int val;
    Node *next = nullptr, *random = nullptr;
    explicit Node(int value) : val(value) {}
};
ListNode* listOf(const vector<int>& data, ListNode* tail = nullptr) {
    for (auto it = data.rbegin(); it != data.rend(); ++it) tail = new ListNode(*it, tail);
    return tail;
}
ListNode* advanceNode(ListNode* p, int count) {
    if (count < 0) return nullptr;
    while (count-- > 0 && p) p = p->next;
    return p;
}
template <class T = TreeNode>
T* treeOf(vector<optional<int>> data) {
    if (data.empty() || !data[0]) return nullptr;
    T* root = new T(*data[0]);
    queue<T*> q;
    q.push(root);
    int i = 1;
    while (i < data.size()) {
        T* p = q.front();
        q.pop();
        for (T** slot : {&p->left, &p->right}) {
            if (i < data.size() && data[i]) {
                *slot = new T(*data[i]);
                q.push(*slot);
            }
            i++;
        }
    }
    return root;
}
TreeNode* lookupNode(TreeNode* root, int val) {
    vector<TreeNode*> stack;
    if (root) stack.push_back(root);
    while (!stack.empty()) {
        TreeNode* x = stack.back();
        stack.pop_back();
        if (x->val == val) return x;
        if (x->right) stack.push_back(x->right);
        if (x->left) stack.push_back(x->left);
    }
    return nullptr;
}
template <class T>
vector<optional<int>> treeData(T* p) {
    vector<optional<int>> out;
    queue<T*> q;
    q.push(p);
    while (!q.empty()) {
        T* cur = q.front();
        q.pop();
        if (cur) {
            out.push_back(cur->val);
            q.push(cur->left);
            q.push(cur->right);
        } else
            out.push_back(nullopt);
        if (out.size() > 200001) throw runtime_error("cyclic tree");
    }
    while (!out.empty() && !out.back()) out.pop_back();
    return out;
}
vector<int> listData(ListNode* p) {
    vector<int> out;
    for (; p; p = p->next) {
        out.push_back(p->val);
        if (out.size() > 100000) throw runtime_error("cyclic list");
    }
    return out;
}
void render(bool b) { cout << (b ? "true" : "false"); }
void render(int v) { cout << v; }
void render(long v) { cout << v; }
void render(long long v) { cout << v; }
void render(unsigned v) { cout << v; }
void render(unsigned long v) { cout << v; }
void render(unsigned long long v) { cout << v; }
void render(double v) { cout << setprecision(17) << v; }
void render(const string& s) {
    cout << '"';
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\')
            cout << '\\' << ch;
        else if (ch < 32)
            cout << "\\u" << hex << setw(4) << setfill('0') << int(ch) << dec << setfill(' ');
        else
            cout << ch;
    }
    cout << '"';
}
void render(char c) { render(string(1, c)); }
void render(nullptr_t) { cout << "null"; }
void render(const optional<int>& v) {
    if (v)
        render(*v);
    else
        render(nullptr);
}
void render(TreeNode*);
void render(ListNode*);
template <class T>
void render(const vector<T>& v) {
    cout << '[';
    bool first = true;
    for (const auto& x : v) {
        if (!first) cout << ',';
        first = false;
        render(x);
    }
    cout << ']';
}
void render(TreeNode* t) { render(treeData(t)); }
void render(ListNode* t) { render(listData(t)); }
template <class T>
void emit(const T& v) {
    render(v);
    cout << '\n';
}
void emitNull() { emit(nullptr); }

vector<ListNode*> nodeOrder(ListNode* head) {
    vector<ListNode*> nodes;
    for (; head; head = head->next) {
        if (nodes.size() >= 100000) throw runtime_error("cyclic list");
        nodes.push_back(head);
    }
    return nodes;
}
void ensure(bool ok) {
    if (!ok) throw runtime_error("input or node identity changed");
}
