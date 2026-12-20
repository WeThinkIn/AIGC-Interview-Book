# 3. 无重复字符的最长子串

Hot 100 · 第 8 题 · 滑动窗口

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-substring-without-repeating-characters/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../42/README.md) · [下一题](../438/README.md)

找出不含重复字符的最长连续子串，返回它的长度。

**数据范围与要求**　字符串可为空，最长 100,000 个字符。输入可能含字母、数字、符号和空格。连续子串中的空格也参与判重。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 0.69 个百分点，内存击败率低 9.87 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764025693/) | 1036/1036 | 93 ms | 99.96% | 19.8 MB | 41.52% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764026162/) | 1036/1036 | 145 ms | 99.21% | 19.9 MB | 14.82% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764165523/) | 1036/1036 | 6 ms | 95.79% | 18.4 MB | 86.12% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764227685/) | 1036/1036 | 7 ms | 95.11% | 17.6 MB | 95.98% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764165581/) | 1036/1036 | 5 ms | 99.55% | 47.2 MB | 47.26% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764227985/) | 1036/1036 | 11 ms | 88.82% | 47.3 MB | 24.10% |

</div>

## 按字符的上次位置跳过冲突

窗口用半开区间 [left, end) 表示。after[c] 存的是上一次读到字符 c 后，左端必须到达的位置。读新字符时只在这个位置更靠右时更新 left，就能一次跳过冲突。

手推 abba。读完前两个字符，窗口是 ab。第二个 b 把左端推到下标 2。最后一个 a 的旧位置在下标 0，已经离开窗口，左端必须留在 2。最后的窗口为 ba，答案是 2。

### 手推一例

输入为 `s = "tmmzuxt"`。

输出 `5`。

第二个 m 出现时，窗口左端从 0 移到 2。最后读到 t 时，旧的 t 在下标 0，已不在窗口内。保留下标 2 到 6 的 mzuxt，长度为 5。

### 为什么成立

加入一个字符前，窗口内各字符互异。加入后唯一可能冲突的是刚读入的字符。如果上次出现落在窗口内，左端必须越过它，且越过这一处就足够。由此每一步都保留以当前字符结尾的最长合法后缀，各步最大值就是全局答案。

时间复杂度为 `ASCII 下 O(n)`，辅助空间为 `ASCII 下 O(1)`。

ASCII 分支只分配 128 个槽，直接索引。非 ASCII 分支用字典保存出现过的字符，按哈希操作平均常数时间计算，辅助空间为 O(d)，d 是不同字符数。两种分支都按 Python 字符计数。若业务按用户可见字符计数，还需先划分字素簇。

### 边界条件

把 left 直接赋成 after[c] 会在 abba 的最后一步向左回退。测试穷举由 a、b 与空格组成、长度不超过 7 的字符串，并与所有连续子串比较。

### 如何选解法

记录上次下标可以一步跳过很长的重复区间。只记录当前窗口有哪些字符，则要逐个移出过期字符。虽然后一种写法有内层循环，但每个字符最多入窗一次、出窗一次。若输入从英文字母扩展到任意字符，应重新核对数组下标范围。

### Python 3 · 基础解

```python
from collections import defaultdict


class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        # after[c] 是字符 c 上一次出现位置的后一位。
        after = [0] * 128 if s.isascii() else defaultdict(int)
        left = best = 0
        for end, c in enumerate(map(ord, s), 1):
            if after[c] > left:
                left = after[c]
            after[c] = end
            if end - left > best:
                best = end - left
        return best
```

## 用字典适应不同字符集

字典只保存见过的字符及其最近下标。若上次位置仍在窗口中，左端移到该位置的下一格。可直接处理 Unicode 字符，期望时间 O(n)，辅助空间 O(d)，d 为不同字符数。

### Python 3 · 对照解

```python
class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        last = {}
        left = best = 0
        for right, char in enumerate(s):
            previous = last.get(char, -1)
            if previous >= left:
                left = previous + 1
            last[char] = right
            width = right - left + 1
            if width > best:
                best = width
        return best
```

## C++ 与 Java 的实现细节

下标表保存字符上一次出现的位置加一，零自然表示尚未出现。窗口左端只前进，固定字符集下时间 O(n)，辅助空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int lengthOfLongestSubstring(string s) {
        int last[256] = {}, start = 0, best = 0;
        for (int i = 0; i < s.size(); i++) {
            unsigned char c = s[i];
            start = max(start, last[c]);
            best = max(best, i - start + 1);
            last[c] = i + 1;
        }
        return best;
    }
};
```

## C++ · 从左端移除字符，直到窗口内没有重复

窗口内每种字符至多出现一次。右端字符已在窗口内时，一直收缩左端，直到移除上一次出现的该字符。左右指针各走至多 n 步，时间 O(n)，辅助空间 O(σ)，σ 是字符集大小。

### C++ · 对照解

```cpp
class Solution {
public:
    int lengthOfLongestSubstring(string s) {
        bool inside[256] = {};
        int l = 0, best = 0;
        for (int r = 0; r < s.size(); r++) {
            unsigned char c = s[r];
            while (inside[c])
                inside[(unsigned char)s[l++]] = false;
            inside[c] = true;
            best = max(best, r - l + 1);
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int lengthOfLongestSubstring(String s) {
        int[] last = new int[128];
        int start = 0, best = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            start = Math.max(start, last[c]);
            best = Math.max(best, i - start + 1);
            last[c] = i + 1;
        }
        return best;
    }
}
```

## Java · 从左端移除字符，直到窗口内没有重复

窗口内每种字符至多出现一次。右端字符已在窗口内时，一直收缩左端，直到移除上一次出现的该字符。左右指针各走至多 n 步，时间 O(n)，辅助空间 O(σ)，σ 是字符集大小。

### Java · 对照解

```java
class Solution {
    public int lengthOfLongestSubstring(String s) {
        boolean[] inside = new boolean[128];
        int l = 0, best = 0;
        for (int r = 0; r < s.length(); r++) {
            char c = s.charAt(r);
            while (inside[c])
                inside[s.charAt(l++)] = false;
            inside[c] = true;
            best = Math.max(best, r - l + 1);
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,280 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 3` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
