# 324. 摆动排序 II

中等 · 算法 · [原题](https://leetcode.cn/problems/wiggle-sort-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../323/README.md) · [下一题](../325/README.md)

原地重排整数，使相邻关系严格按小、大、小、大交替。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/wiggle-sort-ii/submissions/764044586/) | 52/52 | 11 ms | 33.55% | 20.5 MB | 25.81% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/wiggle-sort-ii/submissions/764145803/) | 52/52 | 3 ms | 92.90% | 20.3 MB | 75.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从大到小依次填峰位和谷位

用计数桶从大到小取值。先依次填入所有奇数下标作为峰，再用较小一半从大到小填偶数下标作为谷。

### 为什么成立

同一峰两侧的谷中，左谷较大。两者在降序序列中相隔峰位总数，若相等就有过多相同值。奇数长度时，能多出现一次的值只能占据全部谷位，因此也不会跨越峰谷边界。

时间复杂度为 `O(n+U)，U 为值域大小`，辅助空间为 `O(U)，题设 U 为 5001`。

### 边界条件

题目保证存在可行排列且值在 0 到 5000 之间。两半都要按同一降序填，避免中位数挤在相邻位置。

### Python 3 · 基础解

```python
class Solution:
    def wiggleSort(self, nums):
        counts = [0] * 5001
        for x in nums:
            counts[x] += 1
        v = 5000
        for start in (1, 0):
            for i in range(start, len(nums), 2):
                while not counts[v]:
                    v -= 1
                nums[i] = v
                counts[v] -= 1
```

## 倒序排列后分片交错写回

把较大的半段倒序放入奇数下标，较小的半段倒序放入偶数下标。借助切片批量写回原数组。

每个峰值与左侧谷值在降序数组中相距 ⌊n/2⌋ 位，右侧谷值不大于左侧谷值。若左谷与峰相等，至少有 ⌊n/2⌋+1 个相同元素。偶数长度无解，奇数长度只能把这些元素全部放到谷位且其余都更大，此时前半段恰好全是更大的值，也不会相等。

时间为 O(n log n)，辅助空间为 O(n)。输入保证有解。比较排序可省去扫描固定值域的工作，但会增加排序、切片的临时存储，未实现进阶的原地常数空间。

### Python 3 · 对照解

```python
class Solution:
    def wiggleSort(self, nums):
        a = sorted(nums, reverse=True)
        p = len(nums) // 2
        nums[1::2] = a[:p]
        nums[::2] = a[p:]
```

## C++ 与 Java 的实现细节

先选出中位数，按奇数下标在前、偶数下标在后的虚拟顺序做三路划分。大值优先放奇数位，小值从偶数位末端倒放，避免相邻位置被中位数同时占据。期望时间 O(n)，原地划分使用 O(1) 工作空间。

### C++

```cpp
class Solution {
public:
    void wiggleSort(vector<int>& nums) {
        int n = nums.size();
        nth_element(nums.begin(), nums.begin() + n / 2, nums.end());
        int pivot = nums[n / 2];
        auto at = [&](int i) -> int& { return nums[(2 * i + 1) % (n | 1)]; };
        int i = 0, l = 0, r = n - 1;
        while (i <= r) {
            if (at(i) > pivot)
                swap(at(i++), at(l++));
            else if (at(i) < pivot)
                swap(at(i), at(r--));
            else
                i++;
        }
    }
};
```

### Java

```java
class Solution {
    private void swap(int[] a, int i, int j) {
        int x = a[i];
        a[i] = a[j];
        a[j] = x;
    }
    private int median(int[] a) {
        int l = 0, r = a.length - 1, target = a.length / 2;
        while (l < r) {
            int pivot = a[java.util.concurrent.ThreadLocalRandom.current().nextInt(l, r + 1)];
            int i = l, left = l, right = r;
            while (i <= right) {
                if (a[i] < pivot)
                    swap(a, left++, i++);
                else if (a[i] > pivot)
                    swap(a, i, right--);
                else
                    i++;
            }
            if (target < left)
                r = left - 1;
            else if (target > right)
                l = right + 1;
            else
                return pivot;
        }
        return a[l];
    }
    public void wiggleSort(int[] nums) {
        int n = nums.length, pivot = median(nums), m = n | 1;
        int l = 0, i = 0, r = n - 1;
        while (i <= r) {
            int k = (2 * i + 1) % m;
            if (nums[k] > pivot) {
                swap(nums, k, (2 * (l++) + 1) % m);
                i++;
            } else if (nums[k] < pivot)
                swap(nums, k, (2 * r-- + 1) % m);
            else
                i++;
        }
    }
}
```

## 本地复核

基础解 通过 2 + 80 组、对照解 通过 2 + 80 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
