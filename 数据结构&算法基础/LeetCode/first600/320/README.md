# 320. 列举单词的全部缩写

中等 · 算法 · [原题](https://leetcode.cn/problems/generalized-abbreviation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../319/README.md) · [下一题](../321/README.md)

枚举一个单词所有合法缩写，连续省略的一段用一个长度表示。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0320.Generalized%20Abbreviation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 把连续省略的字符延迟写成一个数

按顺序决定每个位置保留还是省略。省略时只增加计数，在保留字符前或到达结尾时一次输出累计长度。

### 为什么成立

一组保留下标唯一确定其余被省略的连续段。每个位置恰有两种选择，枚举覆盖所有下标集合，延迟写入避免出现相邻数字段。

时间复杂度为 `O(n·2ⁿ)`，辅助空间为 `O(n)，不计输出`。

### 边界条件

不省略任何字符和省略整个单词都合法。零个省略字符不输出数字。

### Python 3

```python
class Solution:
    def generateAbbreviations(self, word):
        ans = []
        buf = []

        def go(i, skip):
            if i == len(word):
                ans.append("".join(buf) + (str(skip) if skip else ""))
                return
            go(i + 1, skip + 1)
            if skip:
                buf.append(str(skip))
            buf.append(word[i])
            go(i + 1, 0)
            buf.pop()
            if skip:
                buf.pop()

        go(0, 0)
        return ans
```

## C++ 与 Java 的实现细节

每一位独立选择保留或省略。连续省略长度暂存在计数器内，只有遇到保留字母或词尾才写入结果，避免相邻数字段。时间 O(n·2^n)，除输出外空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> generateAbbreviations(string word) {
        vector<string> out;
        string path;
        auto dfs = [&](auto&& self, int i, int count) -> void {
            int len = path.size();
            if (i < word.size()) self(self, i + 1, count + 1);
            if (count) path += to_string(count);
            if (i == word.size())
                out.push_back(path);
            else {
                path += word[i];
                self(self, i + 1, 0);
            }
            path.resize(len);
        };
        dfs(dfs, 0, 0);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(String s, int i, int cnt, StringBuilder path, List<String> out) {
        int len = path.length();
        if (i < s.length()) dfs(s, i + 1, cnt + 1, path, out);
        if (cnt != 0) path.append(cnt);
        if (i == s.length())
            out.add(path.toString());
        else {
            path.append(s.charAt(i));
            dfs(s, i + 1, 0, path, out);
        }
        path.setLength(len);
    }
    public List<String> generateAbbreviations(String word) {
        List<String> out = new ArrayList<>();
        dfs(word, 0, 0, new StringBuilder(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 5 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
