# 22. 括号生成

中等 · 算法 · [原题](https://leetcode.cn/problems/generate-parentheses/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../21/README.md) · [下一题](../23/README.md)

列出恰好使用 n 对圆括号的全部合法字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764029373/) | 8/8 | 0 ms | 100.00% | 19.1 MB | 82.01% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764167606/) | 8/8 | 1 ms | 82.72% | 10 MB | 91.72% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764167683/) | 8/8 | 0 ms | 100.00% | 43.5 MB | 81.48% |

</div>

## 只扩展右括号不超过左括号的前缀

记录已放置的左右括号数。左括号未达到 n 时允许继续放左括号。右括号数严格少于左括号数时才允许闭合一对。右括号达到 n 就可以输出。

### 为什么成立

合法串任一前缀的右括号数都不会更多，否则该前缀已无法修复。每个保留的前缀都能补成合法串，每个完整字符串在搜索树上有唯一的选择序列。Cₙ 是第 n 个卡特兰数。

时间复杂度为 `O(n·Cₙ)`，辅助空间为 `O(n) 不含输出`。

### 边界条件

n=3 应当得到 5 个不同结果。只检查最终左右数量相等会接受一开始就闭合的非法字符串。

### Python 3

```python
class Solution:
    def generateParenthesis(self, n: int):
        path, result = [], []

        def visit(opens, closes):
            if closes == n:
                result.append("".join(path))
                return
            if opens < n:
                path.append("(")
                visit(opens + 1, closes)
                path.pop()
            if closes < opens:
                path.append(")")
                visit(opens, closes + 1)
                path.pop()

        visit(0, 0)
        return result
```

## C++ 与 Java 的实现细节

未用完左括号时可以继续打开，已打开的括号多于已闭合的括号时才能关闭。只构造合法前缀，时间 O(nCₙ)，Cₙ 为第 n 个卡特兰数，辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> generateParenthesis(int n) {
        string s(2 * n, ' ');
        vector<string> ans;
        auto dfs = [&](auto&& self, int a, int b) -> void {
            if (b == n) {
                ans.push_back(s);
                return;
            }
            if (a < n) {
                s[a + b] = '(';
                self(self, a + 1, b);
            }
            if (b < a) {
                s[a + b] = ')';
                self(self, a, b + 1);
            }
        };
        dfs(dfs, 0, 0);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private void build(char[] line, int left, int right, List<String> ans) {
        if (right * 2 == line.length) {
            ans.add(new String(line));
            return;
        }
        if (left * 2 < line.length) {
            line[left + right] = '(';
            build(line, left + 1, right, ans);
        }
        if (right < left) {
            line[left + right] = ')';
            build(line, left, right + 1, ans);
        }
    }
    public List<String> generateParenthesis(int n) {
        List<String> ans = new ArrayList<>();
        build(new char[n * 2], 0, 0, ans);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 8 组、C++ 通过 2 + 6 组、Java 通过 2 + 6 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
