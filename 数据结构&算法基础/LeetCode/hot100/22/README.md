# 22. 括号生成

Hot 100 · 第 59 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/generate-parentheses/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../39/README.md) · [下一题](../79/README.md)

列出恰好使用 n 对圆括号的全部合法字符串。

**数据范围与要求**　括号对数为 1 到 8，生成的每条字符串恰好有 2n 个字符。n 为 8 时共有 1,430 种合法结果。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[第三解](extended.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764029373/) | 8/8 | 0 ms | 100.00% | 19.1 MB | 82.01% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764229972/) | 8/8 | 0 ms | 100.00% | 19.3 MB | 44.07% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764167606/) | 8/8 | 1 ms | 82.72% | 10 MB | 91.72% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764230021/) | 8/8 | 2 ms | 81.03% | 9.9 MB | 92.28% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764237679/) | 8/8 | 0 ms | 100.00% | 9.4 MB | 99.40% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764167683/) | 8/8 | 0 ms | 100.00% | 43.5 MB | 81.48% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764230065/) | 8/8 | 4 ms | 5.52% | 43.8 MB | 27.68% |

</div>

## 只扩展右括号不超过左括号的前缀

记录已放置的左右括号数。左括号未达到 n 时允许继续放左括号。右括号数严格少于左括号数时才允许闭合一对。右括号达到 n 就可以输出。

### 手推一例

输入为 `n = 2`。

一种合法输出 `["(())","()()"]`。

第一个字符只能是左括号。第二个字符若仍为左括号，余下只能连续闭合。若第二个字符直接闭合，余下还需放一对括号。两条分支恰好得到两个答案。

### 为什么成立

合法串任一前缀的右括号数都不会更多，否则该前缀已无法修复。每个保留的前缀都能补成合法串，每个完整字符串在搜索树上有唯一的选择序列。Cₙ 是第 n 个卡特兰数。

时间复杂度为 `O(n·Cₙ)`，辅助空间为 `O(n) 不含输出`。

### 边界条件

n=3 应当得到 5 个不同结果。只检查最终左右数量相等会接受一开始就闭合的非法字符串。

### 如何选解法

逐字符生成时，要保证任何前缀里的右括号都不多于左括号。按第一个左括号的配对位置拆分，则可以复用较小规模的合法括号串，但会保存很多中间结果。无论哪种枚举，都必须为每个合法结果写出 2n 个字符。

### Python 3 · 基础解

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

## Python 3 · 以首个左括号的配对位置划分结构

每个非空合法串都能唯一写成 (A)B，其中 A、B 也合法。枚举 A 的括号对数，其余位置就全部属于 B。从零对括号的空串开始，逐级组合更长的答案。Cₙ 为第 n 个卡特兰数，时间 O(nCₙ)，存放各级字符串的总空间 O(nCₙ)。

### Python 3 · 对照解

```python
class Solution:
    def generateParenthesis(self, n: int):
        dp = [[""]]
        for size in range(1, n + 1):
            row = []
            for left in range(size):
                for a in dp[left]:
                    start = "(" + a + ")"
                    row.extend(start + b for b in dp[size - 1 - left])
            dp.append(row)
        return dp[-1]
```

## C++ 与 Java 的实现细节

未用完左括号时可以继续打开，已打开的括号多于已闭合的括号时才能关闭。只构造合法前缀，时间 O(nCₙ)，Cₙ 为第 n 个卡特兰数，辅助空间 O(n)。

### C++ · 基础解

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

## C++ · 以首个左括号的配对位置划分结构

每个非空合法串都能唯一写成 (A)B，其中 A、B 也合法。枚举 A 的括号对数，其余位置就全部属于 B。从零对括号的空串开始，逐级组合更长的答案。Cₙ 为第 n 个卡特兰数，时间 O(nCₙ)，存放各级字符串的总空间 O(nCₙ)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<string> generateParenthesis(int n) {
        vector<vector<string>> dp(n + 1);
        dp[0].push_back("");
        for (int size = 1; size <= n; size++) {
            for (int left = 0; left < size; left++) {
                for (const auto& a : dp[left]) {
                    string prefix = "(" + a + ")";
                    for (const auto& b : dp[size - 1 - left])
                        dp[size].push_back(prefix + b);
                }
            }
        }
        return std::move(dp[n]);
    }
};
```

## C++ · 没有选择时一次补全余下的右括号

只在左括号尚未用完时分支，前缀中右括号的个数不得超过左括号。左括号全部用完后，剩余位置只能放右括号，一次填好即可。结果条数等于第 n 个卡特兰数 Cₙ，用相邻卡特兰数的递推提前预留容量，减少扩容搬移。时间 O(n·Cₙ)，除输出外的空间 O(n)。本题 n 最多为 8，容量递推不会溢出。

### C++ · 第三解

```cpp
class Solution {
    void write(string& path, int pos, int left, int balance, vector<string>& out) {
        if (!left) {
            fill(path.begin() + pos, path.end(), ')');
            out.push_back(path);
            return;
        }
        path[pos] = '(';
        write(path, pos + 1, left - 1, balance + 1, out);
        if (balance) {
            path[pos] = ')';
            write(path, pos + 1, left, balance - 1, out);
        }
    }

public:
    vector<string> generateParenthesis(int n) {
        int count = 1;
        for (int i = 0; i < n; i++)
            count = count * (4 * i + 2) / (i + 2);
        vector<string> out;
        out.reserve(count);
        string path(n * 2, ')');
        write(path, 0, n, 0, out);
        return out;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 以首个左括号的配对位置划分结构

每个非空合法串都能唯一写成 (A)B，其中 A、B 也合法。枚举 A 的括号对数，其余位置就全部属于 B。从零对括号的空串开始，逐级组合更长的答案。Cₙ 为第 n 个卡特兰数，时间 O(nCₙ)，存放各级字符串的总空间 O(nCₙ)。

### Java · 对照解

```java
class Solution {
    public List<String> generateParenthesis(int n) {
        List<List<String>> dp = new ArrayList<>();
        dp.add(Collections.singletonList(""));
        for (int size = 1; size <= n; size++) {
            List<String> row = new ArrayList<>();
            for (int left = 0; left < size; left++) {
                for (String a : dp.get(left)) {
                    String prefix = "(" + a + ")";
                    for (String b : dp.get(size - 1 - left))
                        row.add(prefix + b);
                }
            }
            dp.add(row);
        }
        return dp.get(n);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 8 组、Python 3 · 对照解 通过 2 + 8 组、C++ · 基础解 通过 2 + 6 组、C++ · 对照解 通过 2 + 6 组、C++ · 第三解 通过 2 + 6 组、Java · 基础解 通过 2 + 6 组、Java · 对照解 通过 2 + 6 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 8 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 22` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
