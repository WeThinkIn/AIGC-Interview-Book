# 301. 删除无效的括号

困难 · 算法 · [原题](https://leetcode.cn/problems/remove-invalid-parentheses/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../300/README.md) · [下一题](../302/README.md)

最少删除一些括号，使字符串中的括号合法，返回所有不同结果。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-invalid-parentheses/submissions/764043869/) | 129/129 | 0 ms | 100.00% | 19.1 MB | 98.32% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 正反两次扫描修复失衡前缀

从左向右扫描到第一个右括号过多的位置，只尝试删除此前的一个右括号。修完所有前缀后，翻转字符串并交换括号角色，再处理多余的左括号。

### 为什么成立

失衡前缀必然要删一个右括号，枚举所有可删位置不会丢失最优解。每次只修复一个必要的缺口，反向也只删不可匹配的左括号，所以删除数最少。

时间复杂度为 `最坏 O(n·2ᵖ)，p 为括号数量`，辅助空间为 `O(n²)，不含输出`。

### 边界条件

按删除位置递增搜索，相邻相同右括号只选第一个。翻转第二次才能恢复字母的原始次序。

### Python 3

```python
class Solution:
    def removeInvalidParentheses(self, s):
        out = []

        def trim(text, start, cut, opening, closing):
            balance = 0
            for i in range(start, len(text)):
                if text[i] == opening:
                    balance += 1
                elif text[i] == closing:
                    balance -= 1
                if balance >= 0:
                    continue
                for j in range(cut, i + 1):
                    if text[j] == closing and (j == cut or text[j - 1] != closing):
                        trim(text[:j] + text[j + 1 :], i, j, opening, closing)
                return
            if opening == "(":
                trim(text[::-1], 0, 0, ")", "(")
            else:
                out.append(text[::-1])

        trim(s, 0, 0, "(", ")")
        return out
```

## C++ 与 Java 的实现细节

从左到右找到第一个右括号过量的位置，只在该前缀删除一个右括号，并跳过连续相同的等价选择。反转后交换两种括号再做一遍，就能以最少删除次数处理多余左括号。最坏时间 O(n·2^n)，递归中保留子串占 O(n²) 空间。

### C++

```cpp
class Solution {
public:
    vector<string> removeInvalidParentheses(string s) {
        vector<string> out;
        auto dfs = [&](auto&& self, string t, int start, int cut, char open, char close) -> void {
            int balance = 0;
            for (int i = start; i < t.size(); i++) {
                balance += (t[i] == open) - (t[i] == close);
                if (balance >= 0) continue;
                for (int j = cut; j <= i; j++)
                    if (t[j] == close && (j == cut || t[j - 1] != close))
                        self(self, t.substr(0, j) + t.substr(j + 1), i, j, open, close);
                return;
            }
            reverse(t.begin(), t.end());
            if (open == '(')
                self(self, t, 0, 0, ')', '(');
            else
                out.push_back(t);
        };
        dfs(dfs, s, 0, 0, '(', ')');
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(String s, int start, int cut, char open, char close, List<String> out) {
        int balance = 0;
        for (int i = start; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == open) balance++;
            if (c == close) balance--;
            if (balance >= 0) continue;
            for (int j = cut; j <= i; j++)
                if (s.charAt(j) == close && (j == cut || s.charAt(j - 1) != close))
                    dfs(s.substring(0, j) + s.substring(j + 1), i, j, open, close, out);
            return;
        }
        String t = new StringBuilder(s).reverse().toString();
        if (open == '(')
            dfs(t, 0, 0, ')', '(', out);
        else
            out.add(t);
    }
    public List<String> removeInvalidParentheses(String s) {
        List<String> out = new ArrayList<>();
        dfs(s, 0, 0, '(', ')', out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 203 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
