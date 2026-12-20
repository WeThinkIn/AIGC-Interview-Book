# 128. 最长连续序列

Hot 100 · 第 3 题 · 哈希

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-consecutive-sequence/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [C++ 优化实例](../优化实例.md#change-128) · [上一题](../49/README.md) · [下一题](../283/README.md)

求无序整数数组中最长连续整数段的长度，输入顺序不影响答案。

**数据范围与要求**　数组可以为空，最多 100,000 项，每项在 −10⁹ 到 10⁹ 之间。重复值不延长连续段，题目要求 O(n) 时间。

Python 3 本次推荐[第三解](extended.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[第三解](extended.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[第三解](Extended.java)。与内存击败率最高的版本相比，时间击败率高 0.0080 个百分点，内存击败率低 6.27 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764026882/) | 85/85 | 46 ms | 77.49% | 35.9 MB | 53.99% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764187595/) | 85/85 | 115 ms | 5.08% | 39.1 MB | 5.30% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764236995/) | 85/85 | 25 ms | 99.74% | 32.1 MB | 97.55% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764171966/) | 85/85 | 99 ms | 56.80% | 86.9 MB | 73.73% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764234409/) | 85/85 | 9 ms | 99.65% | 61.5 MB | 91.96% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764237028/) | 85/85 | 2 ms | 99.95% | 59.9 MB | 92.66% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764172010/) | 85/85 | 30 ms | 61.60% | 93.9 MB | 19.91% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764234479/) | 85/85 | 10 ms | 99.91% | 74.7 MB | 99.42% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764237069/) | 85/85 | 6 ms | 99.92% | 76.7 MB | 93.15% |

</div>

## 只从没有前驱的数字开始扩展

先去重。只有当 x−1 不在集合中，才从 x 开始依次探测 x+1、x+2。用第一个缺失值减去起点得到长度。

### 手推一例

输入为 `nums = [8,5,6,8,7,3]`。

输出 `4`。

去重后，只有 3 和 5 的前一个整数不在集合中。从 3 只能走一步，从 5 可以连续访问 5、6、7、8。重复的 8 不增加长度。

### 为什么成立

每个连续段恰有一个最小值。从这个值出发可以覆盖整段，其余元素只检查一次前驱，所以所有内层探测的总次数与不同数字的个数同阶。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

枚举起点时也必须遍历去重后的集合。大量重复起点会让同一段被反复扫描。

### 如何选解法

哈希集合仅从连续段的起点向后查找，期望时间 O(n)，原数组顺序不变。C++ 和 Java 的按字节排序对每个 32 位整数做四轮稳定排序，需要一个等长缓冲区，并会改写原数组。若调用方还要用原顺序，可以选集合版，或先复制输入。值域跨度很大时，直接开整张标记表的成本会远高于保存实际出现的数。

### Python 3 · 基础解

```python
class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        values = set(nums)
        best = 0
        for start in values:
            if start - 1 in values:
                continue
            end = start + 1
            while end in values:
                end += 1
            if end - start > best:
                best = end - start
        return best
```

## Python 3 · 在连续区间的两端记录长度

插入尚未出现的 x 时，x−1 若已出现，必然是左侧连续段的右边界。x+1 同理。把两侧长度相加再加一，只需改写新段两个端点和 x 的记录。重复数直接跳过，期望时间 O(n)，空间 O(n)，可随输入到达逐次更新答案。

### Python 3 · 对照解

```python
class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        size = {}
        best = 0
        get = size.get
        for x in nums:
            if x in size:
                continue
            a, b = get(x - 1, 0), get(x + 1, 0)
            length = a + b + 1
            size[x] = size[x - a] = size[x + b] = length
            if length > best:
                best = length
        return best
```

## Python 3 · 按值域密度切换存在表和散列表

先看最大值与最小值的距离。值域宽度不超过输入长度两倍时，按偏移量把出现过的数字标成 1，零字节隔出的最长连续段就是答案。较稀疏时改用集合，只从没有前驱的数出发扩展，避免为巨大空隙分配内存。重复值只标记一次。设 n 是输入长度，平均时间 O(n)，辅助空间 O(n)。两倍是切换数据结构的经验阈值，不影响正确性。

### Python 3 · 第三解

```python
class Solution:
    def longestConsecutive(self, nums):
        if not nums:
            return 0
        low = min(nums)
        width = max(nums) - low + 1
        if width <= 2 * len(nums):
            flags = bytearray(width)
            for x in nums:
                flags[x - low] = 1
            return max(map(len, flags.split(b"\0")))
        seen = set(nums)
        best = 0
        for x in seen:
            if x - 1 not in seen:
                stop = x + 1
                while stop in seen:
                    stop += 1
                if stop - x > best:
                    best = stop - x
        return best
```

## C++ 与 Java 的实现细节

遍历去重集合，只从不存在前驱的数开始向右扩展。这样每条连续段只被扫描一次，期望 O(n) 时间，O(n) 空间。

### C++ · 基础解

```cpp
class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        unordered_set<int> s(nums.begin(), nums.end());
        int best = 0;
        for (int x : s) {
            if (x != INT_MIN && s.count(x - 1)) continue;
            int y = x;
            while (y != INT_MAX && s.count(y + 1)) ++y;
            best = max(best, y - x + 1);
        }
        return best;
    }
};
```

## C++ · 四轮按字节稳定排序，再线性扫描

32 位整数从最低字节开始依次做稳定计数排序，最高字节翻转符号位，使所有负数排在非负数之前。扫描时跳过重复值，只在相邻两项相差一时延长当前段。四轮处理的时间 O(n+256)，辅助空间 O(n+256)。这版会改变数组的原有次序。

### C++ · 对照解

```cpp
class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        if (nums.empty()) return 0;
        vector<int> buffer(nums.size());
        for (int shift = 0; shift < 32; shift += 8) {
            int start[256] = {};
            auto key = [&](int x) {
                return ((static_cast<unsigned>(x) ^ 0x80000000u) >> shift) & 255u;
            };
            for (int v : nums)
                ++start[key(v)];
            int total = 0;
            for (int& c : start) {
                int f = c;
                c = total;
                total += f;
            }
            for (int v : nums)
                buffer[start[key(v)]++] = v;
            nums.swap(buffer);
        }
        int best = 1, run = 1;
        for (size_t i = 1; i < nums.size(); ++i) {
            if (nums[i] == nums[i - 1]) continue;
            if ((long long)nums[i] - nums[i - 1] == 1)
                ++run;
            else
                run = 1;
            best = max(best, run);
        }
        return best;
    }
};
```

## C++ · 在稠密值域上改用字节标记

先找到最小值和最大值，算出整个值域的长度 U。若 U 不超过输入长度 n 的八倍，使用字节标记实际出现的数，顺序扫描最长连续段。跨度更大时改用哈希集合，只从没有前驱的值开始计数。这样无需按极大的值域分配数组。稠密分支为 O(n+U) 时间，稀疏分支期望 O(n) 时间，辅助空间均为 O(n)。八倍是控制分配量的经验参数，不影响答案。

### C++ · 第三解

```cpp
class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        if (nums.empty()) return 0;
        auto bounds = minmax_element(nums.begin(), nums.end());
        int low = *bounds.first, high = *bounds.second;
        long long span = (long long)high - low + 1;
        int best = 0;
        if (span <= 8LL * nums.size()) {
            vector<unsigned char> seen(span);
            for (int x : nums)
                seen[x - low] = 1;
            int run = 0;
            for (auto flag : seen) {
                run = flag ? run + 1 : 0;
                best = max(best, run);
            }
            return best;
        }
        unordered_set<int> present;
        present.reserve(nums.size());
        present.insert(nums.begin(), nums.end());
        for (int x : present) {
            if (x != low && present.count(x - 1)) continue;
            int y = x;
            while (y < high && present.count(y + 1))
                ++y;
            best = max(best, y - x + 1);
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int longestConsecutive(int[] nums) {
        Set<Integer> s = new HashSet<>();
        for (int v : nums) s.add(v);
        int best = 0;
        for (int x : s) {
            if (x != Integer.MIN_VALUE && s.contains(x - 1))
                continue;
            int y = x;
            while (y != Integer.MAX_VALUE && s.contains(y + 1)) y++;
            best = Math.max(best, y - x + 1);
        }
        return best;
    }
}
```

## Java · 四轮按字节稳定排序，再线性扫描

32 位整数从最低字节开始依次做稳定计数排序，最高字节翻转符号位，使所有负数排在非负数之前。扫描时跳过重复值，只在相邻两项相差一时延长当前段。四轮处理的时间 O(n+256)，辅助空间 O(n+256)。这版会改变数组的原有次序。

### Java · 对照解

```java
class Solution {
    public int longestConsecutive(int[] nums) {
        int n = nums.length;
        if (n == 0) return 0;
        int[] a = nums, b = new int[n], starts = new int[256];
        for (int shift = 0; shift < 32; shift += 8) {
            Arrays.fill(starts, 0);
            for (int v : a)
                starts[((v ^ Integer.MIN_VALUE) >>> shift) & 255]++;
            int total = 0;
            for (int i = 0; i < 256; i++) {
                int c = starts[i];
                starts[i] = total;
                total += c;
            }
            for (int v : a)
                b[starts[((v ^ Integer.MIN_VALUE) >>> shift) & 255]++] = v;
            int[] old = a;
            a = b;
            b = old;
        }
        int best = 1, run = 1;
        for (int i = 1; i < n; i++) {
            if (a[i] == a[i - 1]) continue;
            if ((long) a[i] - a[i - 1] == 1)
                run++;
            else
                run = 1;
            if (run > best) best = run;
        }
        return best;
    }
}
```

## Java · 在稠密值域上改用字节标记

先找到最小值和最大值，算出整个值域的长度 U。若 U 不超过输入长度 n 的八倍，使用字节标记实际出现的数，顺序扫描最长连续段。跨度更大时改用哈希集合，只从没有前驱的值开始计数。这样无需按极大的值域分配数组。稠密分支为 O(n+U) 时间，稀疏分支期望 O(n) 时间，辅助空间均为 O(n)。八倍是控制分配量的经验参数，不影响答案。

### Java · 第三解

```java
class Solution {
    public int longestConsecutive(int[] nums) {
        if (nums.length == 0) return 0;
        int low = nums[0], high = low, best = 0;
        for (int x : nums) {
            low = Math.min(low, x);
            high = Math.max(high, x);
        }
        long span = (long) high - low + 1;
        if (span <= 8L * nums.length) {
            byte[] seen = new byte[(int) span];
            for (int x : nums)
                seen[x - low] = 1;
            int run = 0;
            for (byte flag : seen) {
                run = flag != 0 ? run + 1 : 0;
                best = Math.max(best, run);
            }
            return best;
        }
        Set<Integer> present = new HashSet<>(nums.length * 2);
        for (int x : nums)
            present.add(x);
        for (int x : present) {
            if (x != low && present.contains(x - 1)) continue;
            int y = x;
            while (y < high && present.contains(y + 1))
                ++y;
            best = Math.max(best, y - x + 1);
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组、Java · 第三解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 8,008 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 128` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
