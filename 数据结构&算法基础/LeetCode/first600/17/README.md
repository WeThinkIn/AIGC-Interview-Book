# 17. 电话号码的字母组合

中等 · 算法 · [原题](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../16/README.md) · [下一题](../18/README.md)

给定一串 2 到 9 的电话号码按键，列出每位各取一个字母的所有字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764029264/) | 24/24 | 0 ms | 100.00% | 19.3 MB | 20.76% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764167215/) | 24/24 | 0 ms | 100.00% | 8.8 MB | 96.25% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764167290/) | 24/24 | 0 ms | 100.00% | 43.1 MB | 12.24% |

</div>

## 逐位做字母集合的笛卡尔积

使用按数字下标索引的映射。起始有一个空前缀，每处理一位，就把每个已有前缀分别接上当前按键的每个字母。

### 为什么成立

处理完前 i 位，列表恰好包含所有长度为 i 的合法组合。下一位的每个字母都能独立选择，扩展后既不会遗漏也不会重复。P 表示各按键字母数的乘积。

时间复杂度为 `O(nP)`，辅助空间为 `O(nP) 含中间结果`。

### 边界条件

7 和 9 对应四个字母。若兼容空输入，应返回空列表，不能把用于初始化的空前缀当成答案。

### Python 3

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

## C++ 与 Java 的实现细节

每一层只写当前数字对应的一个字符，复用定长缓冲区，直到叶子再拷贝。若结果有 K 个，时间 O(nK)，不计输出的空间 O(n)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
