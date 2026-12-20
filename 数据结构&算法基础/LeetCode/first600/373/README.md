# 373. 查找和最小的 K 对数字

中等 · 算法 · [原题](https://leetcode.cn/problems/find-k-pairs-with-smallest-sums/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../372/README.md) · [下一题](../374/README.md)

给出两个升序数组，找出元素和最小的 k 个跨数组数对。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-k-pairs-with-smallest-sums/submissions/764046215/) | 32/32 | 87 ms | 66.28% | 38.4 MB | 81.42% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/find-k-pairs-with-smallest-sums/submissions/764159356/) | 32/32 | 54 ms | 94.82% | 37.6 MB | 96.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把有序数对矩阵按行多路归并

选择较短数组作为行。每行固定一个值，与另一数组从头向后依次配对。小根堆保存每行尚未输出的最小和，每次弹出后只补入同一行的下一列。

### 为什么成立

每行的和不降，所有未输出数对的最小者必在各行当前候选中。若行数大于 k，后续各行的首项也不小于前 k 行首项，只保留前 k 行即可。r 为 k 和两数组长度的最小值。

时间复杂度为 `O(r+k log(r+1))`，辅助空间为 `O(r)`。

### 边界条件

按下标区分相同数字产生的数对，不能先去重。交换长短数组后要还原原有的输出次序。

### Python 3 · 基础解

```python
from heapq import heapify, heappop, heappush


class Solution:
    def kSmallestPairs(self, nums1, nums2, k):
        if not nums1 or not nums2:
            return []
        swap = len(nums1) > len(nums2)
        a, b = (nums2, nums1) if swap else (nums1, nums2)
        heap = [(a[i] + b[0], i, 0) for i in range(min(k, len(a)))]
        heapify(heap)
        result = []
        while heap and len(result) < k:
            _, i, j = heappop(heap)
            result.append([b[j], a[i]] if swap else [a[i], b[j]])
            if j + 1 < len(b):
                heappush(heap, (a[i] + b[j + 1], i, j + 1))
        return result
```

## 弹出一行首项时才启用下一行

把固定第一个下标的数对看作一行。初始只加入第一行的首项，弹出某行首项后才把下一行首项放入堆，每行内部照常向右推进。

行首的和随行号非递减。尚未启用的行不可能比当前最后一个已启用且未弹出的行首更小，因此延迟放入不会漏掉更优数对。

时间为 O(k log(min(n,k)+1))，n 为第一个数组长度，辅助空间为 O(min(n,k))，不计输出。只在第一列展开下一行，每个下标组合恰好入堆一次。相同值的不同下标仍可产生相同的输出对。

### Python 3 · 对照解

```python
from heapq import heappop, heappush


class Solution:
    def kSmallestPairs(self, nums1, nums2, k):
        if not nums1 or not nums2:
            return []
        heap = [(nums1[0] + nums2[0], 0, 0)]
        ans = []
        while heap and len(ans) < k:
            _, i, j = heappop(heap)
            ans.append([nums1[i], nums2[j]])
            if j + 1 < len(nums2):
                heappush(heap, (nums1[i] + nums2[j + 1], i, j + 1))
            if not j and i + 1 < len(nums1):
                heappush(heap, (nums1[i + 1] + nums2[0], i + 1, 0))
        return ans
```

## C++ 与 Java 的实现细节

固定第一组的下标后，另一组从左往右给出一条非递减的和序列。只把至多 k 条序列的首项放入小根堆，每次弹出后补入该行下一项。令 t=min(k,m)，时间 O(k log(t+1))，辅助空间 O(t)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> kSmallestPairs(vector<int>& nums1, vector<int>& nums2, int k) {
        using Entry = array<int, 3>;
        priority_queue<Entry, vector<Entry>, greater<Entry>> pq;
        for (int i = 0; i < nums1.size() && i < k; i++)
            pq.push({nums1[i] + nums2[0], i, 0});
        vector<vector<int>> out;
        while (!pq.empty() && k-- > 0) {
            auto [sum, i, j] = pq.top();
            pq.pop();
            out.push_back({nums1[i], nums2[j]});
            if (++j < nums2.size()) pq.push({nums1[i] + nums2[j], i, j});
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> kSmallestPairs(int[] nums1, int[] nums2, int k) {
        PriorityQueue<int[]> q = new PriorityQueue<>((a, b) -> Integer.compare(a[0], b[0]));
        for (int i = 0; i < nums1.length && i < k; i++)
            q.add(new int[] {nums1[i] + nums2[0], i, 0});
        List<List<Integer>> out = new ArrayList<>();
        while (!q.isEmpty() && k-- > 0) {
            int[] e = q.remove();
            int i = e[1], j = e[2];
            out.add(Arrays.asList(nums1[i], nums2[j]));
            if (++j < nums2.length) {
                e[0] = nums1[i] + nums2[j];
                e[2] = j;
                q.add(e);
            }
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 90 组、对照解 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
