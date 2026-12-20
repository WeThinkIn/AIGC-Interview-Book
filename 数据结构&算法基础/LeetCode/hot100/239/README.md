# 239. 滑动窗口最大值

Hot 100 · 第 11 题 · 子串

困难 · 算法 · [原题](https://leetcode.cn/problems/sliding-window-maximum/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../560/README.md) · [下一题](../76/README.md)

窗口每次向右移动一格，输出每个长度为 k 的窗口中的最大元素。

**数据范围与要求**　数组长度 n 为 1 到 100,000，元素绝对值不超过 10,000。窗口宽度 k 可以从 1 取到数组全长，结果正好有 n−k+1 项。

Python 3 本次推荐[第三解](extended.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。与内存击败率最高的版本相比，时间击败率高 4.45 个百分点，内存击败率低 65.93 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 2.68 个百分点，内存击败率低 54.46 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764027288/) | 53/53 | 185 ms | 58.67% | 34.9 MB | 20.86% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764032574/) | 53/53 | 169 ms | 87.43% | 34.5 MB | 64.08% |
| [Python 3 · 第三解](extended.py) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764237153/) | 53/53 | 69 ms | 100.00% | 34.3 MB | 71.66% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764173742/) | 53/53 | 20 ms | 89.53% | 133.5 MB | 90.45% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764235836/) | 53/53 | 19 ms | 93.97% | 138.1 MB | 24.52% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764173779/) | 53/53 | 9 ms | 98.94% | 145.1 MB | 44.66% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764235870/) | 53/53 | 12 ms | 96.27% | 134.6 MB | 99.11% |

</div>

## 用递减队列维护尚可能成为最大值的下标

队首移除过期下标。新元素入队前，从尾部删除所有不大于它的值对应的下标。完整窗口出现后，队首下标给出答案。

### 手推一例

输入为 `nums = [4,4,1,3,2]`，`k = 3`。

输出 `[4,4,3]`。

第二个 4 与第一个 4 等高且更晚离开窗口，可以替代第一个。直到窗口移到 [1,3,2]，两个 4 才都已过期，最大值变为 3。

### 为什么成立

被删去的旧元素不比新元素大，又会更早离开。未来任何包含旧元素的窗口也包含新元素。每个下标只进队一次、出队至多一次。

时间复杂度为 `O(n)`，辅助空间为 `O(k)`。

### 边界条件

队里要保存下标才能准确判断过期。相等时留下更新的下标，可以避免长等值段撑满队列。

### 如何选解法

若数据逐个到来，单调队列可以一边读一边输出，最多保留 k 个下标。若整个数组已在内存中，还可按 k 个元素分块，比较块内后缀与下一块前缀的最大值。分别保存两张表需要 O(n) 空间。若按块处理，把后缀最大值暂存到输出位置，再逐步算出前缀，就能把额外空间降到 O(1)。两种方法的总时间都为 O(n)。

### Python 3 · 基础解

```python
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums: list[int], k: int) -> list[int]:
        candidates = deque()
        values = []
        for i, x in enumerate(nums):
            if candidates and candidates[0] <= i - k:
                candidates.popleft()
            while candidates and nums[candidates[-1]] <= x:
                candidates.pop()
            candidates.append(i)
            if i >= k - 1:
                values.append(nums[candidates[0]])
        return values
```

## 用非递增队列直接保存候选值

新值会淘汰队尾严格比它小的所有数。最旧的元素离开窗口时，只有它和队首相等才需要弹出一个副本。

被淘汰的数更小且更早离开，不可能再成为最大值。队列始终按原顺序保留可能成为最大值的元素，队首就是最大值。

时间为 O(n)，辅助空间为 O(k)。相等的值要保留多份，否则旧副本过期时可能误删新副本。

### Python 3 · 对照解

```python
from collections import deque


class Solution:
    def maxSlidingWindow(self, nums, k):
        if k == 1:
            return nums[:]
        if k == len(nums):
            return [max(nums)]
        window = deque()
        out = []
        for i, x in enumerate(nums):
            if i >= k and window[0] == nums[i - k]:
                window.popleft()
            while window and window[-1] < x:
                window.pop()
            window.append(x)
            if i + 1 >= k:
                out.append(window[0])
        return out
```

## Python 3 · 把每块的后缀最大值直接写进输出

把输入按 k 个数分成一块。起点在某一块内的窗口，必然由这一块的后缀与下一块的前缀组成，后一段可以为空。先从右往左把后缀最大值写到对应的输出位置，再向右扫描下一块的前缀，只在它更大时更新答案。最后一块若不满 k 个数，只能作为前缀使用。末尾只有部分起点合法时，先把它们右边的数也纳入后缀。每个输入至多参与两次扫描，时间 O(n)，除输出外的辅助空间 O(1)。需要能够回读数组，不能直接用在只读一次的数据流上。

### Python 3 · 第三解

```python
class Solution:
    def maxSlidingWindow(self, nums, k):
        if k == 1:
            return nums[:]
        last = len(nums) - k
        if not last:
            return [max(nums)]
        result = [0] * (last + 1)
        for start in range(0, last + 1, k):
            end = start + k
            high = min(end - 1, last)
            peak = nums[end - 1]
            for i in range(end - 2, high - 1, -1):
                if nums[i] > peak:
                    peak = nums[i]
            result[high] = peak
            for i in range(high - 1, start - 1, -1):
                if nums[i] > peak:
                    peak = nums[i]
                result[i] = peak
            if high > start:
                peak = nums[end]
                for i in range(start + 1, high + 1):
                    x = nums[i + k - 1]
                    if x > peak:
                        peak = x
                    if peak > result[i]:
                        result[i] = peak
        return result
```

## C++ 与 Java 的实现细节

用下标数组模拟双端队列，队尾弹出不大于新元素的旧值，队首删除过期下标。每个下标进出一次，时间 O(n)。为避免循环取模，队列预分配 O(n) 空间。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        int n = nums.size(), l = 0, r = 0;
        vector<int> out(n + 1 - k), q(n);
        for (int i = 0; i < n; i++) {
            if (l < r && q[l] <= i - k) l++;
            while (l < r && nums[q[r - 1]] <= nums[i]) r--;
            q[r++] = i;
            if (i + 1 >= k) out[i + 1 - k] = nums[q[l]];
        }
        return out;
    }
};
```

## C++ · 按窗口长度分块，合并左右两个极值

将数组划成长度 k 的块。一个窗口最多跨两个块，因此它的最大值等于起点所在块的后缀最大值与终点所在块的前缀最大值二者中较大者。若窗口恰好占满一块，两个值都来自整块。时间 O(n)，辅助空间 O(n)，无需维护双端队列。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        int n = nums.size();
        vector<int> prefix(n), suffix(n), ans(n - k + 1);
        for (int i = 0; i < n; i++) {
            prefix[i] = i % k == 0 ? nums[i] : max(prefix[i - 1], nums[i]);
            int h = n - 1 - i;
            suffix[h] = (h == n - 1 || (h + 1) % k == 0) ? nums[h] : max(suffix[h + 1], nums[h]);
        }
        for (int i = 0; i + k <= n; i++)
            ans[i] = max(suffix[i], prefix[i + k - 1]);
        return ans;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int[] maxSlidingWindow(int[] nums, int k) {
        int n = nums.length, l = 0, r = 0;
        int[] out = new int[n + 1 - k], q = new int[n];
        for (int i = 0; i < n; i++) {
            if (l < r && q[l] <= i - k)
                l++;
            while (l < r && nums[q[r - 1]] <= nums[i]) r--;
            q[r++] = i;
            if (i + 1 >= k)
                out[i + 1 - k] = nums[q[l]];
        }
        return out;
    }
}
```

## Java · 按窗口长度分块，合并左右两个极值

将数组划成长度 k 的块。一个窗口最多跨两个块，因此它的最大值等于起点所在块的后缀最大值与终点所在块的前缀最大值二者中较大者。若窗口恰好占满一块，两个值都来自整块。时间 O(n)，辅助空间 O(n)，无需维护双端队列。

### Java · 对照解

```java
class Solution {
    public int[] maxSlidingWindow(int[] nums, int k) {
        int n = nums.length;
        int[] prefix = new int[n], suffix = new int[n], ans = new int[n - k + 1];
        for (int i = 0; i < n; i++) {
            prefix[i] = i % k == 0 ? nums[i] : Math.max(prefix[i - 1], nums[i]);
            int h = n - 1 - i;
            suffix[h] =
                (h == n - 1 || (h + 1) % k == 0) ? nums[h] : Math.max(suffix[h + 1], nums[h]);
        }
        for (int i = 0; i + k <= n; i++)
            ans[i] = Math.max(suffix[i], prefix[i + k - 1]);
        return ans;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 46 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 73,812 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 239` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
