# 282. 给表达式添加运算符

困难 · 算法 · [原题](https://leetcode.cn/problems/expression-add-operators/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../281/README.md) · [下一题](../283/README.md)

在数字串相邻位置选择连接、加、减或乘，列出所有等于目标且无非法前导零的表达式。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/expression-add-operators/submissions/764040326/) | 25/25 | 422 ms | 32.41% | 19.5 MB | 19.44% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/expression-add-operators/submissions/764145720/) | 25/25 | 35 ms | 100.00% | 19.3 MB | 88.57% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 保留上一个带符号乘积，处理乘法优先级

每次枚举下一个操作数的结束位置，同时维护当前总值和最后一个带符号的乘积。加入乘法时先从总值扣除末项，再加回末项乘以新数的结果。

### 为什么成立

加减会开启新的带符号项，乘法只改变最后一项。这个表示让每一步都遵循正常运算优先级，每一种合法表达式又对应唯一的数字切分和运算符选择。

时间复杂度为 `O(n·4ⁿ) 上界`，辅助空间为 `O(n²) 含路径字符串`。

### 边界条件

以零开始的操作数只能是单个零。减号后的末项必须为负数，否则继续乘法时会恢复出错误的符号。

### Python 3 · 基础解

```python
class Solution:
    def addOperators(self, num, target):
        answer = []

        def search(i, expr, total, term):
            if i == len(num):
                if total == target:
                    answer.append(expr)
                return
            x = 0
            for j in range(i, len(num)):
                if j > i and num[i] == "0":
                    break
                x = x * 10 + ord(num[j]) - 48
                digits = num[i : j + 1]
                if i == 0:
                    search(j + 1, digits, x, x)
                else:
                    search(j + 1, expr + "+" + digits, total + x, x)
                    search(j + 1, expr + "-" + digits, total - x, -x)
                    search(
                        j + 1, expr + "*" + digits, total - term + term * x, term * x
                    )

        search(0, "", 0, 0)
        return answer
```

## 预存候选数字并用剩余位数给搜索剪枝

预先列出每个位置可切出的整数。搜索中把已结算的加减项与最后一个带符号乘积拆开保存，最后一段直接判断三个运算的结果。

把相邻两段非负十进制数拼接，所得值不小于两段的和或积。因此剩余串能形成的各乘积绝对值之和不超过其整串数值 R。若最后一项为 t，未结算的贡献绝对值至多为 |t| + max(1, |t|)·R，越界分支可跳过。

时间为 最坏 O(n·4ⁿ)，辅助空间为 O(n³)，不含输出。数字零只能单独成段。预存 O(n²) 个片段包含 O(n³) 个字符，题目限制长度不超过十。

### Python 3 · 对照解

```python
class Solution:
    def addOperators(self, num, target):
        n = len(num)
        choices = []
        for i in range(n):
            end = i + 1 if num[i] == "0" else n
            choices.append(
                [(j, int(num[i:j]), num[i:j]) for j in range(i + 1, end + 1)]
            )
        suffix = [int(num[i:]) for i in range(n)]
        ans = []

        def dfs(i, base, last, text):
            rest = suffix[i]
            if abs(target - base) > abs(last) + max(1, abs(last)) * rest:
                return
            for j, x, digits in choices[i]:
                v = base + last
                if j == n:
                    if v + x == target:
                        ans.append(text + "+" + digits)
                    if v - x == target:
                        ans.append(text + "-" + digits)
                    if base + last * x == target:
                        ans.append(text + "*" + digits)
                else:
                    dfs(j, v, x, text + "+" + digits)
                    dfs(j, v, -x, text + "-" + digits)
                    dfs(j, base, last * x, text + "*" + digits)

        for i, x, digits in choices[0]:
            if i < n:
                dfs(i, 0, x, digits)
            elif x == target:
                ans.append(digits)
        return ans
```

## C++ 与 Java 的实现细节

枚举每个操作数的右端点，多位数不允许以零开头。记录已算出的值和最后一个带符号乘积，插入乘号时撤销末项并改加新乘积。用 64 位保存中间结果。最坏时间 O(n·4^n)，不计结果的空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> addOperators(string num, int target) {
        vector<string> out;
        string path;
        path.reserve(num.size() * 2);
        auto dfs = [&](auto&& self, int i, long long value, long long last) -> void {
            if (i == num.size()) {
                if (value == target) out.push_back(path);
                return;
            }
            int start = path.size();
            long long x = 0;
            for (int j = i; j < num.size(); j++) {
                if (j != i && num[i] == '0') break;
                x = x * 10 + num[j] - '0';
                if (i) path += '+';
                path.append(num, i, j - i + 1);
                if (!i)
                    self(self, j + 1, x, x);
                else {
                    self(self, j + 1, value + x, x);
                    path[start] = '-';
                    self(self, j + 1, value - x, -x);
                    path[start] = '*';
                    self(self, j + 1, value - last + last * x, last * x);
                }
                path.resize(start);
            }
        };
        dfs(dfs, 0, 0, 0);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(
        String s, int target, int i, long value, long last, StringBuilder path, List<String> ans) {
        if (i == s.length()) {
            if (value == target) ans.add(path.toString());
            return;
        }
        long x = 0;
        int start = path.length();
        for (int j = i; j < s.length(); j++) {
            if (j != i && s.charAt(i) == '0') break;
            x = x * 10 + s.charAt(j) - '0';
            if (i != 0) path.append('+');
            path.append(s, i, j + 1);
            if (i == 0)
                dfs(s, target, j + 1, x, x, path, ans);
            else {
                dfs(s, target, j + 1, value + x, x, path, ans);
                path.setCharAt(start, '-');
                dfs(s, target, j + 1, value - x, -x, path, ans);
                path.setCharAt(start, '*');
                dfs(s, target, j + 1, value - last + last * x, last * x, path, ans);
            }
            path.setLength(start);
        }
    }
    public List<String> addOperators(String num, int target) {
        List<String> ans = new ArrayList<>();
        dfs(num, target, 0, 0, 0, new StringBuilder(), ans);
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 67 组、对照解 通过 3 + 67 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
