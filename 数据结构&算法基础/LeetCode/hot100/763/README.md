# 763. 划分字母区间

Hot 100 · 第 80 题 · 贪心算法

中等 · 算法 · [原题](https://leetcode.cn/problems/partition-labels/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../45/README.md) · [下一题](../70/README.md)

把字符串划分成尽可能多的独立片段，依次返回各段长度。

**数据范围与要求**　输入由 1 到 500 个小写英文字母组成。一个字母的所有出现位置都必须落在同一段，分段数要尽可能多。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 52.23 个百分点，内存击败率低 26.84 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[第三解](Extended.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764030321/) | 118/118 | 4 ms | 42.85% | 18.9 MB | 99.46% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764032770/) | 118/118 | 1 ms | 95.08% | 19 MB | 72.62% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764186506/) | 118/118 | 0 ms | 100.00% | 8.5 MB | 95.96% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764236870/) | 118/118 | 0 ms | 100.00% | 8.4 MB | 99.76% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764186554/) | 118/118 | 5 ms | 33.65% | 42.7 MB | 72.95% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764236883/) | 118/118 | 3 ms | 82.37% | 43 MB | 29.37% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/partition-labels/submissions/764237821/) | 118/118 | 3 ms | 82.37% | 42.5 MB | 98.97% |

</div>

## 把片段右端扩展到所有已见字符的最后位置

第一遍记录每个字符最后出现的下标。第二遍维护当前段必须覆盖的最远位置，遇到新字符时取它的最后位置和既有边界的较大者。到达边界即可切分。

### 手推一例

输入为 `s = "abacdecf"`。

输出 `[3,4,1]`。

首个 a 最后出现在下标 2，中间的 b 不会延长这段，所以第一段是 aba。接下来的 c 到下标 6 才结束，第二段为 cdec，最后的 f 独立成段。

### 为什么成立

边界之前总有某个已经出现的字符在后面还会出现，提前切分会违反要求。到达边界时，当前段涉及的字符都已结束，立刻切分为剩余部分保留最多选择。

时间复杂度为 `O(n)`，辅助空间为 `O(d)`。

### 边界条件

右边界要随扫描不断扩大。d 为不同字符数，若只允许小写字母则至多为 26。

### 如何选解法

预先记录每个字母的最后出现位置，只需保存 26 个下标。也可以在第一次遇到字母时再从后面找它的终点，缓存后每个字母只查一次。若字母种类不再固定，反复从尾部查找的最坏成本会明显增加。

### Python 3 · 基础解

```python
class Solution:
    def partitionLabels(self, s: str):
        last = {ch: i for i, ch in enumerate(s)}
        result = []
        start = end = 0
        for i, ch in enumerate(s):
            end = max(end, last[ch])
            if i == end:
                result.append(i - start + 1)
                start = i + 1
        return result
```

## 用每个字符的最后位置扩展分段

对每种字符调用内建反向查找。以段首字符的最后位置为暂定终点，遇到覆盖范围更远的字符就扩展到那个位置。

当前段内任何字符的最后位置都必须留在本段。终点只在约束要求时扩大，最终取得最靠左的合法切点。

时间为 O(σn) 上界，固定字符集时 O(n)，辅助空间为 O(σ)。σ 为不同字符数，题目中至多二十六。若字符集很大，单次正向扫描记录最后位置更合适。

### Python 3 · 对照解

```python
class Solution:
    def partitionLabels(self, s):
        last = {ch: s.rfind(ch) for ch in set(s)}
        answer = []
        start = 0
        while start < len(s):
            stop = last[s[start]]
            i = start + 1
            while i < stop:
                right = last[s[i]]
                if right > stop:
                    stop = right
                i += 1
            answer.append(stop - start + 1)
            start = stop + 1
        return answer
```

## C++ 与 Java 的实现细节

先把每个小写字母最后一次出现的位置写入长度为 26 的数组。扫到当前片段的最远下标时，片段内的每个字母都已经最后一次出现，此时切开不会拆散任何字母。两轮扫描都为 O(n)，不计返回值只占 O(1) 空间。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> partitionLabels(string s) {
        int last[26] = {};
        for (int i = 0; i < s.size(); ++i)
            last[s[i] - 'a'] = i;
        vector<int> result;
        int left = 0, end = 0;
        for (int i = 0; i < s.size(); ++i) {
            end = max(end, last[s[i] - 'a']);
            if (end == i) {
                result.push_back(i - left + 1);
                left = i + 1;
            }
        }
        return result;
    }
};
```

## C++ · 从段首向右扩张到闭合位置

倒序遍历记录每种字符最后位置的后一格，从段首开始检查尚未覆盖的部分。每读到一个新字符，都把当前右开边界扩张到足以包含其最后出现的位置。每个字符只访问两遍，时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> partitionLabels(string s) {
        vector<int> ans;
        int last[26] = {};
        for (int i = int(s.size()) - 1; i >= 0; --i) {
            int c = s[i] - 'a';
            if (!last[c]) last[c] = i + 1;
        }
        int i = 0;
        while (i < s.size()) {
            int start = i, limit = last[s[i++] - 'a'];
            while (i < limit) {
                limit = max(limit, last[s[i] - 'a']);
                ++i;
            }
            ans.push_back(i - start);
        }
        return ans;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public List<Integer> partitionLabels(String s) {
        int[] last = new int[26];
        for (int i = 0; i < s.length(); i++)
            last[s.charAt(i) - 'a'] = i;
        List<Integer> result = new ArrayList<>();
        int left = 0, end = 0;
        for (int i = 0; i < s.length(); i++) {
            end = Math.max(end, last[s.charAt(i) - 'a']);
            if (i == end) {
                result.add(i - left + 1);
                left = i + 1;
            }
        }
        return result;
    }
}
```

## Java · 从段首向右扩张到闭合位置

第一次看到一种字符时，用 lastIndexOf 查找它最后出现的位置并缓存。只要还未到达片段的最远位置就继续扩张。每种字母最多反向找一次，时间上界 O(σn)，辅助空间 O(σ)。题目只含 26 个小写字母，因此为线性时间。

### Java · 对照解

```java
class Solution {
    public List<Integer> partitionLabels(String s) {
        List<Integer> parts = new ArrayList<>();
        int[] last = new int[26];
        int i = 0;
        while (i < s.length()) {
            int start = i, stop = i;
            while (i <= stop) {
                char c = s.charAt(i++);
                if (last[c - 'a'] == 0) last[c - 'a'] = s.lastIndexOf(c) + 1;
                stop = Math.max(stop, last[c - 'a'] - 1);
            }
            parts.add(i - start);
        }
        return parts;
    }
}
```

## Java · 从右向左记录末次出现，片段抵达串尾就停止

从右向左扫描，第一次遇到某个字母时就知道它的最右下标。再从每一段的首字母出发，逐项扩大必须覆盖的区间。边界已经到达串尾时，余下字符只可能落在当前段内，可以直接结束。否则恰好扫完区间时切分，就得到了最早的合法切点。时间 O(n)，辅助空间 O(σ)，其中 σ 是小写字母表大小。

### Java · 第三解

```java
class Solution {
    public List<Integer> partitionLabels(String s) {
        int n = s.length();
        int[] end = new int[26];
        int distinct = 0;
        for (int i = n - 1; i >= 0 && distinct < 26; i--) {
            int c = s.charAt(i) - 'a';
            if (end[c] == 0) {
                ++distinct;
                end[c] = i + 1;
            }
        }
        List<Integer> result = new ArrayList<>(distinct);
        int left = 0;
        while (left < n) {
            int next = end[s.charAt(left) - 'a'];
            for (int i = left + 1; i < next && next < n; i++)
                next = Math.max(next, end[s.charAt(i) - 'a']);
            result.add(next - left);
            left = next;
        }
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组、Java · 第三解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 763` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
