# 49. 字母异位词分组

中等 · 算法 · [原题](https://leetcode.cn/problems/group-anagrams/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../48/README.md) · [下一题](../50/README.md)

把一组小写英文单词分成若干组，组内单词重排后相同。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比相同，内存击败百分比更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764026826/) | 130/130 | 16 ms | 31.84% | 23.6 MB | 7.64% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764031453/) | 130/130 | 16 ms | 31.84% | 21.5 MB | 91.40% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764169337/) | 130/130 | 16 ms | 63.96% | 24.5 MB | 63.26% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764169386/) | 130/130 | 6 ms | 99.77% | 48.9 MB | 40.88% |

</div>

## 按 26 个字母的出现次数分组

逐个统计每个字母出现的次数，把固定顺序的 26 个计数转为元组。字典用元组定位所属组，原字符串仍放在结果里。

### 为什么成立

重排只改变位置，不改变任何字母的数量。反过来，两个词若每一项计数相同，按字母表顺序重建就得到同一串。n 是单词数，L 是总字符数，g 是分组数。

时间复杂度为 `O(L + 26n) 期望`，辅助空间为 `O(26g + n)`。

### 边界条件

空字符串应落入全零组。单纯使用字符集合会把 aab 和 abb 混在一起。

### Python 3 · 基础解

```python
from collections import defaultdict


class Solution:
    def groupAnagrams(self, strs: list[str]) -> list[list[str]]:
        groups = defaultdict(list)
        for word in strs:
            # 题面限定小写英文字母，字符频次唯一决定分组。
            freq = [0] * 26
            for ch in word:
                freq[ord(ch) - 97] += 1
            groups[tuple(freq)].append(word)
        return list(groups.values())
```

## 用排序后的短字符串作键

调用内建排序把每个词转换为唯一的有序字母串，使用这个串作字典键。短词可以减少逐字符执行 Python 指令的开销。

两个词的有序表示相同，当且仅当每个字母出现的次数都相同。空字符串也有唯一的表示。

时间为 O(∑ Lᵢ log(Lᵢ+1)+n)，辅助空间为 O(n+∑ Lᵢ)。Lᵢ 是第 i 个词的长度。排序的渐近代价高于固定字母表计数，实测快慢与词长分布有关。

### Python 3 · 对照解

```python
from collections import defaultdict


class Solution:
    def groupAnagrams(self, strs):
        groups = defaultdict(list)
        for word in strs:
            groups["".join(sorted(word))].append(word)
        return list(groups.values())
```

## C++ 与 Java 的实现细节

按 26 个字母的频次构造定长哈希键。题目限定单词长度不超过 100，C++ 每项用一个字节即可。S 个字符和 n 个单词的期望时间为 O(S+26n)，每个分组额外保存 26 个计数。

### C++

```cpp
class Solution {
public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<string, vector<string>> groups;
        groups.reserve(strs.size());
        for (auto& w : strs) {
            string key(26, 0);
            for (char c : w) ++key[c - 'a'];
            groups[key].push_back(w);
        }
        vector<vector<string>> out;
        out.reserve(groups.size());
        for (auto& [k, g] : groups) out.push_back(move(g));
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<String>> groupAnagrams(String[] strs) {
        Map<String, List<String>> groups = new HashMap<>();
        for (String w : strs) {
            char[] freq = new char[26];
            for (int i = 0; i < w.length(); i++) freq[w.charAt(i) - 'a']++;
            String key = new String(freq);
            groups.computeIfAbsent(key, k -> new ArrayList<>()).add(w);
        }
        return new ArrayList<>(groups.values());
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
