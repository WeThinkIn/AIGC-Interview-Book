# 249. 移位字符串分组

中等 · 算法 · [原题](https://leetcode.cn/problems/group-shifted-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../248/README.md) · [下一题](../250/README.md)

将能够通过全串统一循环移位互相转换的字符串放在同一组。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0249.Group%20Shifted%20Strings/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按相对首字母的循环位移分组

以各串第一个字符为基准，计算每个字符与它在模二十六下的差，并把差值元组用作分组键。

### 为什么成立

统一平移不会改变相对差。反过来，差值向量相同时只要把首字母平移到目标位置，其他字符也会同时对齐。

时间复杂度为 `O(L) 期望时间，L 为总字符数`，辅助空间为 `O(L)`。

### 边界条件

元组长度参与比较，避免把长度不同的串混为一组。单字母串都会归到同一组。

### Python 3

```python
from collections import defaultdict


class Solution:
    def groupStrings(self, strings):
        groups = defaultdict(list)
        for s in strings:
            key = tuple((ord(c) - ord(s[0])) % 26 for c in s)
            groups[key].append(s)
        return list(groups.values())
```

## C++ 与 Java 的实现细节

把首字母统一平移到 a，其他位按同一偏移量模 26。两个字符串能由整体轮换互相得到，恰好对应相同的规范串。总长度为 S，期望时间与空间 O(S)。

### C++

```cpp
class Solution {
public:
    vector<vector<string>> groupStrings(vector<string>& strings) {
        unordered_map<string, vector<string>> groups;
        for (auto& word : strings) {
            string k = word;
            for (auto& c : k)
                c = 'a' + (c - word[0] + 26) % 26;
            groups[k].push_back(word);
        }
        vector<vector<string>> ans;
        for (auto& [_, g] : groups)
            ans.push_back(move(g));
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<List<String>> groupStrings(String[] strings) {
        Map<String, List<String>> groups = new HashMap<>();
        for (String word : strings) {
            char[] k = word.toCharArray();
            for (int i = 0; i < k.length; i++)
                k[i] = (char) ('a' + (k[i] - word.charAt(0) + 26) % 26);
            groups.computeIfAbsent(new String(k), x -> new ArrayList<>()).add(word);
        }
        return new ArrayList<>(groups.values());
    }
}
```

## 本地复核

Python 3 通过 1 项断言、C++ 通过 0 + 1 组、Java 通过 0 + 1 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
