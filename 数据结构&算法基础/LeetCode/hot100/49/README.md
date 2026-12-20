# 49. 字母异位词分组

Hot 100 · 第 2 题 · 哈希

中等 · 算法 · [原题](https://leetcode.cn/problems/group-anagrams/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../1/README.md) · [下一题](../128/README.md)

把只需调整字母顺序就能互相转换的单词放入同一组，返回所有分组。

**数据范围与要求**　单词数在 1 到 10,000 之间。每个单词由 0 到 100 个小写英文字母组成。空串可以出现多次，分组后仍须保留每一份。

Python 3 本次推荐[第三解](variant.py)。与内存击败率最高的版本相比，时间击败率高 36.15 个百分点，内存击败率低 56.06 个百分点。若优先内存，可看[对照解](alternative.py)。

C++ 本次推荐[第三解](extended.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764026826/) | 130/130 | 16 ms | 31.84% | 23.6 MB | 7.64% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764031453/) | 130/130 | 16 ms | 31.84% | 21.5 MB | 91.40% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764187142/) | 130/130 | 13 ms | 67.98% | 21.9 MB | 35.34% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764169337/) | 130/130 | 16 ms | 63.96% | 24.5 MB | 63.26% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764231983/) | 130/130 | 14 ms | 81.50% | 23.8 MB | 89.96% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764236966/) | 130/130 | 8 ms | 97.67% | 22.2 MB | 99.46% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764169386/) | 130/130 | 6 ms | 99.77% | 48.9 MB | 40.88% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764232035/) | 130/130 | 7 ms | 98.25% | 48.9 MB | 40.16% |

</div>

## 按 26 个字母的出现次数分组

逐个统计每个字母出现的次数，把固定顺序的 26 个计数转为元组。字典用元组定位所属组，原字符串仍放在结果里。

### 手推一例

输入为 `strs = ["tea","bat","eat","ate"]`。

一种合法输出 `[["tea","eat","ate"],["bat"]]`。

tea、eat、ate 各含一个 a、一个 e 和一个 t，重排后同为 aet。bat 多出 b、少了 e，必须单独成组。输出允许改变组和组内的顺序。

### 为什么成立

重排只改变位置，不改变任何字母的数量。反过来，两个词若每一项计数相同，按字母表顺序重建就得到同一串。n 是单词数，L 是总字符数，g 是分组数。

时间复杂度为 `O(L + 26n) 期望`，辅助空间为 `O(26g + n)`。

### 边界条件

空字符串应落入全零组。单纯使用字符集合会把 aab 和 abb 混在一起。

### 如何选解法

若单词很短，直接排序字符可以省去初始化频数表的成本。遇到长单词，统计 26 种字母的次数更有吸引力。用整数压缩计数时，每种字母必须留够位数。例如最长单词有 100 个字符，每种字母至少要留 7 位，否则 64 个相同字母就会向相邻字段进位。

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

## Python 3 · 把 26 个计数编码成一个整数

每个字母分配互不重叠的二进制位段。位段宽度按最长单词计算，使任意字符的计数都不会进位到相邻位段。把各字符对应的权重相加即可得到精确的频次签名。题设中词长至多 100，整数位宽有界。若单词数为 n，总字符数为 L，期望时间 O(n+L)，不计结果的额外空间 O(n)。

### Python 3 · 第三解

```python
class Solution:
    def groupAnagrams(self, strs: list[str]) -> list[list[str]]:
        width = max(map(len, strs), default=0).bit_length() or 1
        weights = {chr(i + 97): 1 << (i * width) for i in range(26)}
        value = weights.__getitem__
        groups = {}
        for word in strs:
            key = sum(map(value, word))
            groups.setdefault(key, []).append(word)
        return list(groups.values())
```

## C++ 与 Java 的实现细节

用 26 个计数构成分组键。两个词只有在每个字母出现次数都相等时才会分到同一组，哈希冲突由键的相等性判断区分。单词长度最多为 100，C++ 每个计数只用一个字节，Java 用 char 数组构造字符串键。设 n 个单词共有 S 个字符、g 个组，期望时间 O(S+26n)。除输出外，需要 O(26g) 的键空间。C++ 还按 n 个词预留了哈希桶，额外占用 O(n) 空间。

### C++ · 基础解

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

## C++ · 把有序字符序列作为严格的分组标识

每个字符串先复制再按字符排序，得到的键只由各字母出现次数决定。所有空字符串也会落入同一组。若有 n 个单词，最大词长 L，期望时间 O(nL log(L+1)+n)，保存各组键的最坏空间 O(n(L+1))。对很短的单词，排序版可避免构造固定长度的计数表。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<string, size_t> bucket;
        bucket.reserve(strs.size());
        vector<vector<string>> out;
        for (const auto& w : strs) {
            string key = w;
            sort(key.begin(), key.end());
            auto [it, added] = bucket.try_emplace(move(key), out.size());
            if (added) out.emplace_back();
            out[it->second].push_back(w);
        }
        return out;
    }
};
```

## C++ · 用三个整数保存 26 个独立计数

每个字母占 7 位，一个 64 位整数保存 9 个计数，三个整数足够容纳 26 个字母。单词长不超过 100，不会向相邻字段进位。哈希函数只决定查询位置，分组仍要求三个整数完全相同。设 n 个词总长 S，组数 g，期望时间 O(S+n)，除输出外空间 O(n+g)，包含预留哈希桶。若单词长度可能达到 128，就要扩大字段或改用普通计数表。

### C++ · 第三解

```cpp
class Solution {
    using Key = array<unsigned long long, 3>;
    struct Hash {
        size_t operator()(const Key& x) const {
            unsigned long long h = x[0];
            for (int i = 1; i < 3; ++i)
                h ^= x[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<Key, size_t, Hash> index;
        index.reserve(strs.size());
        vector<vector<string>> out;
        for (const auto& s : strs) {
            Key key{};
            for (char c : s) {
                int x = c - 'a';
                key[x / 9] += 1ULL << ((x % 9) * 7);
            }
            auto slot = index.try_emplace(key, out.size());
            if (slot.second) out.emplace_back();
            out[slot.first->second].push_back(s);
        }
        return out;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 把有序字符序列作为严格的分组标识

每个字符串先复制再按字符排序，得到的键只由各字母出现次数决定。所有空字符串也会落入同一组。若有 n 个单词，最大词长 L，期望时间 O(nL log(L+1)+n)，保存各组键的最坏空间 O(n(L+1))。对很短的单词，排序版可避免构造固定长度的计数表。

### Java · 对照解

```java
class Solution {
    public List<List<String>> groupAnagrams(String[] strs) {
        Map<String, List<String>> groups = new HashMap<>(strs.length);
        for (String s : strs) {
            char[] seq = s.toCharArray();
            Arrays.sort(seq);
            String key = new String(seq);
            List<String> group = groups.get(key);
            if (group == null) {
                group = new ArrayList<>();
                groups.put(key, group);
            }
            group.add(s);
        }
        return new ArrayList<>(groups.values());
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 714 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 49` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
