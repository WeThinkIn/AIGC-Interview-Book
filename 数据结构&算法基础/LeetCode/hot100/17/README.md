# 17. 电话号码的字母组合

Hot 100 · 第 57 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../78/README.md) · [下一题](../39/README.md)

按电话按键的字母映射，为输入的每一位各选一个字母，返回所有可能的字符串。

**数据范围与要求**　输入长度为 1 到 4，每个数字在 2 到 9 之间。每位最多对应 4 个字母，组合总数不超过 4⁴ = 256。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764029264/) | 24/24 | 0 ms | 100.00% | 19.3 MB | 20.76% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764229532/) | 24/24 | 0 ms | 100.00% | 18.9 MB | 99.81% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764167215/) | 24/24 | 0 ms | 100.00% | 8.8 MB | 96.25% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764229576/) | 24/24 | 0 ms | 100.00% | 8.9 MB | 86.01% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764167290/) | 24/24 | 0 ms | 100.00% | 43.1 MB | 12.24% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764229623/) | 24/24 | 0 ms | 100.00% | 42.7 MB | 68.48% |

</div>

## 逐位做字母集合的笛卡尔积

使用按数字下标索引的映射。起始有一个空前缀，每处理一位，就把每个已有前缀分别接上当前按键的每个字母。

### 手推一例

输入为 `digits = "27"`。

一种合法输出 `["ap","aq","ar","as","bp","bq","br","bs","cp","cq","cr","cs"]`。

数字 2 对应 abc，数字 7 对应 pqrs。第一位选 a 时，第二位可以取 p、q、r、s，得到四种组合。把第一位换成 b 或 c 后各有四种，共 12 种。

### 为什么成立

处理完前 i 位，列表恰好包含所有长度为 i 的合法组合。下一位的每个字母都能独立选择，扩展后既不会遗漏也不会重复。P 表示各按键字母数的乘积。

时间复杂度为 `O(nP)`，辅助空间为 `O(nP) 含中间结果`。

### 边界条件

7 和 9 对应四个字母。若兼容空输入，应返回空列表，不能把用于初始化的空前缀当成答案。

### 如何选解法

设每个按键对应 dᵢ 个字母，输出个数是所有 dᵢ 的乘积。递归在相同前缀上继续扩展，按序号拆分则可直接构造第几个组合。由于 7 和 9 各有四个字母，按统一三进制换算会遗漏结果。

### Python 3 · 基础解

```python
class Solution:
    def letterCombinations(self, digits: str):
        if not digits:
            return []
        groups = ("", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz")
        result = [""]
        for digit in digits:
            letters = groups[int(digit)]
            result = [prefix + ch for prefix in result for ch in letters]
        return result
```

## Python 3 · 枚举按键字母集合的笛卡尔积

每个数字恰好选一个字母。先把数字映射为一组字符串，再逐个连接笛卡尔积产生的元组，避免保存每一轮的前缀列表。若输入长度为 n，组合数为 K，时间 O(nK)，不计输出的辅助空间 O(n)。

### Python 3 · 对照解

```python
from itertools import product


class Solution:
    def letterCombinations(self, digits: str):
        if not digits:
            return []
        keys = ("", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz")
        groups = [keys[ord(ch) - 48] for ch in digits]
        return list(map("".join, product(*groups)))
```

## C++ 与 Java 的实现细节

每一层只写当前数字对应的一个字符，复用定长缓冲区，直到叶子再拷贝。若结果有 K 个，时间 O(nK)，不计输出的空间 O(n)。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<string> letterCombinations(string digits) {
        vector<string> out;
        if (digits.empty()) return out;
        static const string letters[] = {"",    "",    "abc",  "def", "ghi",
                                         "jkl", "mno", "pqrs", "tuv", "wxyz"};
        string word = digits;
        auto dfs = [&](auto&& self, int i) -> void {
            if (i == digits.size()) {
                out.push_back(word);
                return;
            }
            for (char c : letters[digits[i] - '0']) {
                word[i] = c;
                self(self, i + 1);
            }
        };
        dfs(dfs, 0);
        return out;
    }
};
```

## C++ · 将组合序号拆成不同进制的数位

第 i 位可选的字母数决定该位的进制。每个序号从末位起反复取余、整除，就能唯一还原一组字母。若长度为 n，组合总数为 K，时间 O(nK)，不计输出的辅助空间 O(n)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<string> letterCombinations(string digits) {
        if (digits.empty()) return {};
        static const string letters[] = {"",    "",    "abc",  "def", "ghi",
                                         "jkl", "mno", "pqrs", "tuv", "wxyz"};
        int count = 1;
        for (char c : digits)
            count *= letters[c - '0'].size();
        vector<string> out;
        out.reserve(count);
        string s = digits;
        for (int code = 0; code < count; ++code) {
            int x = code;
            for (int i = int(digits.size()) - 1; i >= 0; i--) {
                const string& choices = letters[digits[i] - '0'];
                s[i] = choices[x % choices.size()];
                x /= choices.size();
            }
            out.push_back(s);
        }
        return out;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private static final String[] KEYS = {
        "", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"};
    private void fill(String digits, int i, char[] buffer, List<String> out) {
        if (i == digits.length()) {
            out.add(new String(buffer));
            return;
        }
        String letters = KEYS[digits.charAt(i) - '0'];
        for (int j = 0; j < letters.length(); j++) {
            buffer[i] = letters.charAt(j);
            fill(digits, i + 1, buffer, out);
        }
    }
    public List<String> letterCombinations(String digits) {
        List<String> out = new ArrayList<>();
        if (!digits.isEmpty())
            fill(digits, 0, new char[digits.length()], out);
        return out;
    }
}
```

## Java · 将组合序号拆成不同进制的数位

第 i 位可选的字母数决定该位的进制。每个序号从末位起反复取余、整除，就能唯一还原一组字母。若长度为 n，组合总数为 K，时间 O(nK)，不计输出的辅助空间 O(n)。

### Java · 对照解

```java
class Solution {
    public List<String> letterCombinations(String digits) {
        if (digits.isEmpty()) return new ArrayList<>();
        String[] keys = {"", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"};
        int count = 1, n = digits.length();
        for (int i = 0; i < n; i++)
            count *= keys[digits.charAt(i) - '0'].length();
        List<String> result = new ArrayList<>(count);
        char[] value = new char[n];
        for (int code = 0; code < count; code++) {
            int x = code;
            for (int i = n - 1; i >= 0; --i) {
                String options = keys[digits.charAt(i) - '0'];
                value[i] = options.charAt(x % options.length());
                x /= options.length();
            }
            result.add(new String(value));
        }
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 588 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 17` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
