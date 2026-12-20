# 241. 为运算表达式设计优先级

中等 · 算法 · [原题](https://leetcode.cn/problems/different-ways-to-add-parentheses/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../240/README.md) · [下一题](../242/README.md)

用不同括号顺序计算只含加减乘与非负整数的表达式，返回所有结果并保留重复值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/different-ways-to-add-parentheses/submissions/764040111/) | 25/25 | 0 ms | 100.00% | 19.3 MB | 48.31% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 枚举最后执行的运算，缓存左右子表达式

枚举区间中的每个运算符作为最后一步，对它两侧的子区间递归求值，再把每对左右结果按该运算组合。没有运算符时将整个区间解析成一个数。

### 为什么成立

每种完整加括号的方式都有唯一的最后运算符，它把表达式划分为两个独立子问题。枚举所有分界和左右结果组合，没有遗漏或重复计算同一树形。P 为缓存的结果条目总数。

时间复杂度为 `O(n³+P)`，辅助空间为 `O(n²+P)`。

### 边界条件

两个不同括号方案可能得出相同数值，不能用集合去重。连续数字必须整体作为一个操作数。

### Python 3

```python
from functools import cache


class Solution:
    def diffWaysToCompute(self, expression):
        @cache
        def solve(left, right):
            out = []
            for i in range(left, right):
                op = expression[i]
                if op.isdigit():
                    continue
                for a in solve(left, i):
                    for b in solve(i + 1, right):
                        out.append(
                            a + b if op == "+" else a - b if op == "-" else a * b
                        )
            return out or [int(expression[left:right])]

        return solve(0, len(expression))
```

## C++ 与 Java 的实现细节

把某个运算符当作最后一次运算，组合左右两个区间所有答案并保留重复值。缓存各区间，代价由返回结果的数量主导。若有 k 个运算符，结果有第 k 个卡特兰数那么多，时间和存储都随之增长。

### C++

```cpp
class Solution {
public:
    vector<int> diffWaysToCompute(string expression) {
        int n = expression.size();
        vector<vector<vector<int>>> memo(n, vector<vector<int>>(n));
        auto solve = [&](auto&& self, int l, int r) -> const vector<int>& {
            auto& out = memo[l][r];
            if (!out.empty()) return out;
            for (int i = l; i <= r; i++) {
                char c = expression[i];
                if (isdigit(c)) continue;
                const auto& a = self(self, l, i - 1);
                const auto& b = self(self, i + 1, r);
                for (int x : a)
                    for (int y : b)
                        out.push_back(c == '+' ? x + y : c == '-' ? x - y : x * y);
            }
            if (out.empty()) out.push_back(stoi(expression.substr(l, r - l + 1)));
            return out;
        };
        return solve(solve, 0, n - 1);
    }
};
```

### Java

```java
class Solution {
    private List<Integer> solve(String s, int l, int r, List<Integer>[][] memo) {
        if (memo[l][r] != null) return memo[l][r];
        List<Integer> out = new ArrayList<>();
        for (int i = l; i <= r; i++) {
            char c = s.charAt(i);
            if (Character.isDigit(c)) continue;
            List<Integer> a = solve(s, l, i - 1, memo), b = solve(s, i + 1, r, memo);
            for (int x : a)
                for (int y : b)
                    out.add(c == '+' ? x + y : c == '-' ? x - y : x * y);
        }
        if (out.isEmpty()) out.add(Integer.parseInt(s.substring(l, r + 1)));
        return memo[l][r] = out;
    }
    public List<Integer> diffWaysToCompute(String expression) {
        int n = expression.length();
        List<Integer>[][] memo = new List[n][n];
        return solve(expression, 0, n - 1, memo);
    }
}
```

## 本地复核

Python 3 通过 2 + 64 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
