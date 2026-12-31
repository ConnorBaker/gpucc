	.arch armv8-a
	.file	"rich.c"
	.text
	.section	.data.table,"aw"
	.align	3
	.type	table, %object
	.size	table, 128
table:
	.xword	1
	.xword	2
	.xword	3
	.xword	5
	.xword	8
	.xword	13
	.zero	80
	.section	.rodata
	.align	3
.LC0:
	.string	"zero"
	.align	3
.LC1:
	.string	"one"
	.align	3
.LC2:
	.string	"two"
	.align	3
.LC3:
	.string	"three"
	.section	.data.rel.ro.local.names,"aw"
	.align	3
	.type	names, %object
	.size	names, 32
names:
	.xword	.LC0
	.xword	.LC1
	.xword	.LC2
	.xword	.LC3
	.global	global_value
	.section	.data.global_value,"aw"
	.align	2
	.type	global_value, %object
	.size	global_value, 4
global_value:
	.word	42
	.global	global_array
	.section	.data.global_array,"aw"
	.align	3
	.type	global_array, %object
	.size	global_array, 32
global_array:
	.xword	-1
	.xword	2
	.xword	-3
	.xword	4
	.section	.bss.bss_counter,"aw",@nobits
	.align	2
	.type	bss_counter, %object
	.size	bss_counter, 4
bss_counter:
	.zero	4
	.global	big_buffer
	.section	.bss.big_buffer,"aw",@nobits
	.align	3
	.type	big_buffer, %object
	.size	big_buffer, 4096
big_buffer:
	.zero	4096
	.global	tls_value
	.section	.tdata.tls_value,"awT",@progbits
	.align	2
	.type	tls_value, %object
	.size	tls_value, 4
tls_value:
	.word	7
	.global	tls_zero
	.section	.tbss.tls_zero,"awT",@nobits
	.align	3
	.type	tls_zero, %object
	.size	tls_zero, 8
tls_zero:
	.zero	8
	.section	.tdata.tls_static,"awT",@progbits
	.align	2
	.type	tls_static, %object
	.size	tls_static, 4
tls_static:
	.word	3
	.section	.text.weak_hook,"ax",@progbits
	.align	2
	.weak	weak_hook
	.type	weak_hook, %function
weak_hook:
.LFB0:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	w0, [sp, 12]
	ldr	w0, [sp, 12]
	add	w0, w0, 1
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE0:
	.size	weak_hook, .-weak_hook
	.section	.text.hidden_helper,"ax",@progbits
	.align	2
	.global	hidden_helper
	.hidden	hidden_helper
	.type	hidden_helper, %function
hidden_helper:
.LFB1:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	w0, [sp, 12]
	ldr	w1, [sp, 12]
	mov	w0, w1
	lsl	w0, w0, 1
	add	w0, w0, w1
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE1:
	.size	hidden_helper, .-hidden_helper
	.section	.text.mix,"ax",@progbits
	.align	2
	.type	mix, %function
mix:
.LFB2:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	x0, [sp, 8]
	str	x1, [sp]
	ldr	x0, [sp]
	lsr	x0, x0, 7
	ldr	x1, [sp, 8]
	eor	x0, x1, x0
	str	x0, [sp, 8]
	ldr	x1, [sp, 8]
	mov	x0, 31765
	movk	x0, 0x7f4a, lsl 16
	movk	x0, 0x79b9, lsl 32
	movk	x0, 0x9e37, lsl 48
	mul	x0, x1, x0
	str	x0, [sp, 8]
	ldr	x0, [sp, 8]
	lsl	x0, x0, 13
	ldr	x1, [sp, 8]
	eor	x0, x1, x0
	str	x0, [sp, 8]
	ldr	x1, [sp]
	mov	x0, 40041
	movk	x0, 0x9cb5, lsl 16
	movk	x0, 0x4544, lsl 32
	movk	x0, 0xc6f, lsl 48
	umulh	x0, x1, x0
	sub	x2, x1, x0
	lsr	x2, x2, 1
	add	x0, x0, x2
	lsr	x0, x0, 19
	mov	x2, 16963
	movk	x2, 0xf, lsl 16
	mul	x0, x0, x2
	sub	x0, x1, x0
	ldr	x1, [sp, 8]
	add	x0, x0, x1
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE2:
	.size	mix, .-mix
	.global	__aarch64_ldadd8_acq_rel
	.section	.text.atomic_add,"ax",@progbits
	.align	2
	.global	atomic_add
	.type	atomic_add, %function
atomic_add:
.LFB3:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	x0, [sp, 24]
	str	x1, [sp, 16]
	ldr	x1, [sp, 24]
	ldr	x0, [sp, 16]
	bl	__aarch64_ldadd8_acq_rel
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE3:
	.size	atomic_add, .-atomic_add
	.global	__aarch64_swp4_acq_rel
	.section	.text.atomic_xchg,"ax",@progbits
	.align	2
	.global	atomic_xchg
	.type	atomic_xchg, %function
atomic_xchg:
.LFB4:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	x0, [sp, 24]
	str	w1, [sp, 20]
	ldr	x1, [sp, 24]
	ldr	w0, [sp, 20]
	bl	__aarch64_swp4_acq_rel
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE4:
	.size	atomic_xchg, .-atomic_xchg
	.global	__aarch64_cas8_acq_rel
	.section	.text.atomic_cas,"ax",@progbits
	.align	2
	.global	atomic_cas
	.type	atomic_cas, %function
atomic_cas:
.LFB5:
	.cfi_startproc
	stp	x29, x30, [sp, -64]!
	.cfi_def_cfa_offset 64
	.cfi_offset 29, -64
	.cfi_offset 30, -56
	mov	x29, sp
	str	x19, [sp, 16]
	.cfi_offset 19, -48
	str	x0, [sp, 56]
	str	x1, [sp, 48]
	str	x2, [sp, 40]
	ldr	x1, [sp, 56]
	ldr	x0, [sp, 48]
	ldr	x19, [x0]
	ldr	x0, [sp, 40]
	mov	x2, x1
	mov	x1, x0
	mov	x0, x19
	bl	__aarch64_cas8_acq_rel
	cmp	x0, x19
	mov	x2, x0
	cset	w0, eq
	cmp	w0, 0
	bne	.L12
	ldr	x1, [sp, 48]
	str	x2, [x1]
.L12:
	ldr	x19, [sp, 16]
	ldp	x29, x30, [sp], 64
	.cfi_restore 30
	.cfi_restore 29
	.cfi_restore 19
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE5:
	.size	atomic_cas, .-atomic_cas
	.global	__aarch64_ldset1_rel
	.section	.text.atomic_or8,"ax",@progbits
	.align	2
	.global	atomic_or8
	.type	atomic_or8, %function
atomic_or8:
.LFB6:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	x0, [sp, 24]
	strb	w1, [sp, 23]
	ldr	x1, [sp, 24]
	ldrb	w0, [sp, 23]
	bl	__aarch64_ldset1_rel
	and	w0, w0, 255
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE6:
	.size	atomic_or8, .-atomic_or8
	.global	__aarch64_ldclr2_acq
	.section	.text.atomic_and16,"ax",@progbits
	.align	2
	.global	atomic_and16
	.type	atomic_and16, %function
atomic_and16:
.LFB7:
	.cfi_startproc
	stp	x29, x30, [sp, -48]!
	.cfi_def_cfa_offset 48
	.cfi_offset 29, -48
	.cfi_offset 30, -40
	mov	x29, sp
	str	x19, [sp, 16]
	.cfi_offset 19, -32
	str	x0, [sp, 40]
	strh	w1, [sp, 38]
	ldr	x0, [sp, 40]
	ldrh	w19, [sp, 38]
	mvn	w2, w19
	mov	x1, x0
	mov	w0, w2
	bl	__aarch64_ldclr2_acq
	and	w0, w0, w19
	and	w0, w0, 65535
	ldr	x19, [sp, 16]
	ldp	x29, x30, [sp], 48
	.cfi_restore 30
	.cfi_restore 29
	.cfi_restore 19
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE7:
	.size	atomic_and16, .-atomic_and16
	.section	.text.atomic_store,"ax",@progbits
	.align	2
	.global	atomic_store
	.type	atomic_store, %function
atomic_store:
.LFB8:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	x0, [sp, 8]
	str	x1, [sp]
	ldr	x1, [sp]
	ldr	x0, [sp, 8]
	stlr	x1, [x0]
	nop
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE8:
	.size	atomic_store, .-atomic_store
	.section	.text.atomic_load,"ax",@progbits
	.align	2
	.global	atomic_load
	.type	atomic_load, %function
atomic_load:
.LFB9:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	x0, [sp, 8]
	ldr	x0, [sp, 8]
	ldar	x0, [x0]
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE9:
	.size	atomic_load, .-atomic_load
	.section	.text.barrier,"ax",@progbits
	.align	2
	.global	barrier
	.type	barrier, %function
barrier:
.LFB10:
	.cfi_startproc
	dmb	ish
	nop
	ret
	.cfi_endproc
.LFE10:
	.size	barrier, .-barrier
	.section	.text.classify,"ax",@progbits
	.align	2
	.global	classify
	.type	classify, %function
classify:
.LFB11:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	w0, [sp, 28]
	ldr	w0, [sp, 28]
	cmp	w0, 9
	beq	.L23
	ldr	w0, [sp, 28]
	cmp	w0, 9
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 7
	beq	.L25
	ldr	w0, [sp, 28]
	cmp	w0, 7
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 6
	beq	.L26
	ldr	w0, [sp, 28]
	cmp	w0, 6
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 5
	beq	.L27
	ldr	w0, [sp, 28]
	cmp	w0, 5
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 4
	beq	.L28
	ldr	w0, [sp, 28]
	cmp	w0, 4
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 3
	beq	.L29
	ldr	w0, [sp, 28]
	cmp	w0, 3
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 2
	beq	.L30
	ldr	w0, [sp, 28]
	cmp	w0, 2
	bgt	.L24
	ldr	w0, [sp, 28]
	cmp	w0, 0
	beq	.L31
	ldr	w0, [sp, 28]
	cmp	w0, 1
	beq	.L32
	b	.L24
.L31:
	mov	w0, 10
	b	.L33
.L32:
	ldr	w0, [sp, 28]
	bl	external_fn
	b	.L33
.L30:
	adrp	x0, bss_counter
	add	x0, x0, :lo12:bss_counter
	ldr	w0, [x0]
	add	w2, w0, 1
	adrp	x1, bss_counter
	add	x1, x1, :lo12:bss_counter
	str	w2, [x1]
	b	.L33
.L29:
	adrp	x0, global_value
	add	x0, x0, :lo12:global_value
	ldr	w1, [x0]
	mov	w0, w1
	lsl	w0, w0, 3
	sub	w0, w0, w1
	b	.L33
.L28:
	ldr	w0, [sp, 28]
	and	w1, w0, 15
	adrp	x0, table
	add	x0, x0, :lo12:table
	sxtw	x1, w1
	ldr	x0, [x0, x1, lsl 3]
	b	.L33
.L27:
	mrs	x0, tpidr_el0
	add	x0, x0, #:tprel_hi12:tls_value, lsl #12
	add	x0, x0, #:tprel_lo12_nc:tls_value
	ldr	w1, [x0]
	mrs	x0, tpidr_el0
	add	x0, x0, #:tprel_hi12:tls_static, lsl #12
	add	x0, x0, #:tprel_lo12_nc:tls_static
	ldr	w0, [x0]
	add	w0, w1, w0
	b	.L33
.L26:
	ldr	w0, [sp, 28]
	bl	hidden_helper
	b	.L33
.L25:
	ldr	w0, [sp, 28]
	bl	weak_hook
	b	.L33
.L23:
	adrp	x0, :got:external_counter
	ldr	x0, [x0, :got_lo12:external_counter]
	ldr	w0, [x0]
	b	.L33
.L24:
	mov	w0, -1
.L33:
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE11:
	.size	classify, .-classify
	.section	.rodata
	.align	3
.LC4:
	.string	"many"
	.section	.text.name_of,"ax",@progbits
	.align	2
	.global	name_of
	.type	name_of, %function
name_of:
.LFB12:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	w0, [sp, 12]
	ldr	w0, [sp, 12]
	cmp	w0, 3
	bhi	.L35
	adrp	x0, names
	add	x0, x0, :lo12:names
	ldr	w1, [sp, 12]
	ldr	x0, [x0, x1, lsl 3]
	b	.L37
.L35:
	adrp	x0, .LC4
	add	x0, x0, :lo12:.LC4
.L37:
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE12:
	.size	name_of, .-name_of
	.section	.text.walk,"ax",@progbits
	.align	2
	.global	walk
	.type	walk, %function
walk:
.LFB13:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	x0, [sp, 24]
	str	x1, [sp, 16]
	b	.L39
.L43:
	ldr	x0, [sp, 24]
	ldr	w0, [x0, 16]
	and	w0, w0, 128
	cmp	w0, 0
	beq	.L40
	ldr	x0, [sp, 24]
	ldr	x0, [x0, 8]
	mov	x1, x0
	ldr	x0, [sp, 16]
	bl	mix
	str	x0, [sp, 16]
	b	.L41
.L40:
	ldr	x0, [sp, 24]
	ldrb	w0, [x0, 20]
	cmp	w0, 120
	bne	.L42
	ldr	x0, [sp, 24]
	ldrb	w0, [x0, 24]
	and	x0, x0, 255
	ldr	x1, [sp, 16]
	add	x0, x1, x0
	str	x0, [sp, 16]
	b	.L41
.L42:
	ldr	x0, [sp, 24]
	ldr	x0, [x0, 8]
	asr	x0, x0, 3
	mov	x1, x0
	ldr	x0, [sp, 16]
	sub	x0, x0, x1
	str	x0, [sp, 16]
.L41:
	ldr	x0, [sp, 24]
	ldr	x0, [x0]
	str	x0, [sp, 24]
.L39:
	ldr	x0, [sp, 24]
	cmp	x0, 0
	bne	.L43
	ldr	x0, [sp, 16]
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE13:
	.size	walk, .-walk
	.section	.text.sum_array,"ax",@progbits
	.align	2
	.global	sum_array
	.type	sum_array, %function
sum_array:
.LFB14:
	.cfi_startproc
	sub	sp, sp, #32
	.cfi_def_cfa_offset 32
	str	x0, [sp, 8]
	str	x1, [sp]
	str	xzr, [sp, 16]
	str	xzr, [sp, 24]
	b	.L46
.L47:
	ldr	x0, [sp, 24]
	lsl	x0, x0, 3
	ldr	x1, [sp, 8]
	add	x0, x1, x0
	ldr	x0, [x0]
	ldr	x1, [sp, 24]
	add	x1, x1, 1
	mul	x0, x0, x1
	ldr	x1, [sp, 16]
	add	x0, x1, x0
	str	x0, [sp, 16]
	ldr	x0, [sp, 24]
	add	x0, x0, 1
	str	x0, [sp, 24]
.L46:
	ldr	x1, [sp, 24]
	ldr	x0, [sp]
	cmp	x1, x0
	bcc	.L47
	adrp	x0, global_array
	add	x0, x0, :lo12:global_array
	ldr	x1, [x0, 16]
	ldr	x0, [sp, 16]
	add	x0, x1, x0
	add	sp, sp, 32
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE14:
	.size	sum_array, .-sum_array
	.section	.text.divmod,"ax",@progbits
	.align	2
	.global	divmod
	.type	divmod, %function
divmod:
.LFB15:
	.cfi_startproc
	sub	sp, sp, #32
	.cfi_def_cfa_offset 32
	str	x0, [sp, 24]
	str	x1, [sp, 16]
	str	w2, [sp, 12]
	str	w3, [sp, 8]
	ldr	x1, [sp, 24]
	ldr	x0, [sp, 16]
	sdiv	x1, x1, x0
	ldr	x0, [sp, 24]
	ldr	x2, [sp, 16]
	sdiv	x3, x0, x2
	ldr	x2, [sp, 16]
	mul	x2, x3, x2
	sub	x0, x0, x2
	add	x1, x1, x0
	ldr	w2, [sp, 12]
	ldr	w0, [sp, 8]
	udiv	w0, w2, w0
	uxtw	x0, w0
	add	x1, x1, x0
	ldr	w0, [sp, 12]
	ldr	w2, [sp, 8]
	udiv	w3, w0, w2
	ldr	w2, [sp, 8]
	mul	w2, w3, w2
	sub	w0, w0, w2
	uxtw	x0, w0
	sub	x1, x1, x0
	ldr	x0, [sp, 24]
	mov	x6, x0
	asr	x0, x0, 63
	mov	x7, x0
	ldr	x0, [sp, 16]
	mov	x4, x0
	mov	x5, 0
	mul	x2, x6, x4
	umulh	x0, x6, x4
	madd	x0, x7, x4, x0
	madd	x0, x6, x5, x0
	mov	x10, x2
	mov	x11, x0
	mov	x8, x11
	mov	x9, 0
	mov	x0, x8
	add	x0, x1, x0
	add	sp, sp, 32
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE15:
	.size	divmod, .-divmod
	.section	.text.bits,"ax",@progbits
	.align	2
	.global	bits
	.type	bits, %function
bits:
.LFB16:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	x0, [sp, 8]
	str	w1, [sp, 4]
	ldr	w0, [sp, 4]
	and	w0, w0, 63
	ldr	x1, [sp, 8]
	lsr	x0, x1, x0
	mov	w2, w0
	ldr	w0, [sp, 4]
	neg	w0, w0
	and	w0, w0, 63
	ldr	x1, [sp, 8]
	lsl	x0, x1, x0
	orr	w1, w2, w0
	ldr	x0, [sp, 8]
	rev	w0, w0
	eor	w0, w1, w0
	ldr	x1, [sp, 8]
	orr	x1, x1, 1
	clz	x1, x1
	eor	w0, w0, w1
	ldr	x1, [sp, 8]
	orr	x1, x1, 1
	rbit	x1, x1
	clz	x1, x1
	eor	w0, w0, w1
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE16:
	.size	bits, .-bits
	.section	.text.select_min,"ax",@progbits
	.align	2
	.global	select_min
	.type	select_min, %function
select_min:
.LFB17:
	.cfi_startproc
	sub	sp, sp, #32
	.cfi_def_cfa_offset 32
	str	w0, [sp, 12]
	str	w1, [sp, 8]
	str	w2, [sp, 4]
	ldr	w0, [sp, 12]
	ldr	w2, [sp, 8]
	ldr	w1, [sp, 8]
	cmp	w2, w0
	csel	w0, w1, w0, le
	str	w0, [sp, 28]
	ldr	w0, [sp, 28]
	ldr	w2, [sp, 4]
	ldr	w1, [sp, 4]
	cmp	w2, w0
	csel	w0, w1, w0, le
	add	sp, sp, 32
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE17:
	.size	select_min, .-select_min
	.section	.text.is_between,"ax",@progbits
	.align	2
	.global	is_between
	.type	is_between, %function
is_between:
.LFB18:
	.cfi_startproc
	sub	sp, sp, #16
	.cfi_def_cfa_offset 16
	str	w0, [sp, 12]
	str	w1, [sp, 8]
	str	w2, [sp, 4]
	ldr	w1, [sp, 12]
	ldr	w0, [sp, 8]
	cmp	w1, w0
	bcc	.L56
	ldr	w1, [sp, 12]
	ldr	w0, [sp, 4]
	cmp	w1, w0
	bhi	.L56
	mov	w0, 1
	b	.L58
.L56:
	mov	w0, 0
.L58:
	add	sp, sp, 16
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE18:
	.size	is_between, .-is_between
	.section	.text.fill,"ax",@progbits
	.align	2
	.global	fill
	.type	fill, %function
fill:
.LFB19:
	.cfi_startproc
	sub	sp, sp, #48
	.cfi_def_cfa_offset 48
	str	x0, [sp, 24]
	strb	w1, [sp, 23]
	str	x2, [sp, 8]
	str	xzr, [sp, 40]
	b	.L60
.L61:
	ldr	x1, [sp, 24]
	ldr	x0, [sp, 40]
	add	x0, x1, x0
	ldrb	w1, [sp, 23]
	strb	w1, [x0]
	ldr	x0, [sp, 40]
	add	x0, x0, 1
	str	x0, [sp, 40]
.L60:
	ldr	x1, [sp, 40]
	ldr	x0, [sp, 8]
	cmp	x1, x0
	bcc	.L61
	nop
	nop
	add	sp, sp, 48
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE19:
	.size	fill, .-fill
	.section	.text.copy_big,"ax",@progbits
	.align	2
	.global	copy_big
	.type	copy_big, %function
copy_big:
.LFB20:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	x0, [sp, 24]
	adrp	x0, big_buffer
	add	x1, x0, :lo12:big_buffer
	ldr	x0, [sp, 24]
	mov	x3, x1
	mov	x1, x0
	mov	x0, 4096
	mov	x2, x0
	mov	x0, x3
	bl	memcpy
	mrs	x0, tpidr_el0
	add	x0, x0, #:tprel_hi12:tls_zero, lsl #12
	add	x0, x0, #:tprel_lo12_nc:tls_zero
	ldr	x0, [x0]
	add	x1, x0, 1
	mrs	x0, tpidr_el0
	add	x0, x0, #:tprel_hi12:tls_zero, lsl #12
	add	x0, x0, #:tprel_lo12_nc:tls_zero
	str	x1, [x0]
	nop
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE20:
	.size	copy_big, .-copy_big
	.section	.rodata
	.align	3
.LC5:
	.string	"%s: %ld (%d args) %s\n"
	.section	.text.report,"ax",@progbits
	.align	2
	.global	report
	.type	report, %function
report:
.LFB21:
	.cfi_startproc
	sub	sp, sp, #144
	.cfi_def_cfa_offset 144
	stp	x29, x30, [sp, 80]
	.cfi_offset 29, -64
	.cfi_offset 30, -56
	add	x29, sp, 80
	str	x0, [sp, 8]
	str	w1, [sp, 4]
	str	x2, [sp, 96]
	str	x3, [sp, 104]
	str	x4, [sp, 112]
	str	x5, [sp, 120]
	str	x6, [sp, 128]
	str	x7, [sp, 136]
	adrp	x0, :got:__stack_chk_guard
	ldr	x0, [x0, :got_lo12:__stack_chk_guard]
	ldr	x1, [x0]
	str	x1, [sp, 72]
	mov	x1, 0
	add	x0, sp, 144
	str	x0, [sp, 40]
	add	x0, sp, 144
	str	x0, [sp, 48]
	add	x0, sp, 96
	str	x0, [sp, 56]
	mov	w0, -48
	str	w0, [sp, 64]
	str	wzr, [sp, 68]
	str	xzr, [sp, 32]
	str	wzr, [sp, 28]
	b	.L64
.L69:
	ldr	w1, [sp, 64]
	ldr	x0, [sp, 40]
	cmp	w1, 0
	blt	.L65
	add	x1, x0, 15
	and	x1, x1, -8
	str	x1, [sp, 40]
	b	.L66
.L65:
	add	w2, w1, 8
	str	w2, [sp, 64]
	ldr	w2, [sp, 64]
	cmp	w2, 0
	ble	.L67
	add	x1, x0, 15
	and	x1, x1, -8
	str	x1, [sp, 40]
	b	.L66
.L67:
	ldr	x2, [sp, 48]
	sxtw	x0, w1
	add	x0, x2, x0
.L66:
	ldr	x0, [x0]
	ldr	x1, [sp, 32]
	add	x0, x1, x0
	str	x0, [sp, 32]
	ldr	w0, [sp, 28]
	add	w0, w0, 1
	str	w0, [sp, 28]
.L64:
	ldr	w1, [sp, 28]
	ldr	w0, [sp, 4]
	cmp	w1, w0
	blt	.L69
	ldr	w0, [sp, 4]
	bl	name_of
	mov	x4, x0
	ldr	w3, [sp, 4]
	ldr	x2, [sp, 32]
	ldr	x1, [sp, 8]
	adrp	x0, .LC5
	add	x0, x0, :lo12:.LC5
	bl	printf
	mov	w1, w0
	adrp	x0, :got:__stack_chk_guard
	ldr	x0, [x0, :got_lo12:__stack_chk_guard]
	ldr	x3, [sp, 72]
	ldr	x2, [x0]
	subs	x3, x3, x2
	mov	x2, 0
	beq	.L71
	bl	__stack_chk_fail
.L71:
	mov	w0, w1
	ldp	x29, x30, [sp, 80]
	add	sp, sp, 144
	.cfi_restore 29
	.cfi_restore 30
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE21:
	.size	report, .-report
	.section	.text.apply,"ax",@progbits
	.align	2
	.global	apply
	.type	apply, %function
apply:
.LFB22:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	x0, [sp, 24]
	str	w1, [sp, 20]
	ldr	x0, [sp, 24]
	cmp	x0, 0
	beq	.L73
	ldr	x1, [sp, 24]
	ldr	w0, [sp, 20]
	blr	x1
	b	.L75
.L73:
	ldr	w0, [sp, 20]
	bl	weak_hook
.L75:
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE22:
	.size	apply, .-apply
	.section	.text.tail,"ax",@progbits
	.align	2
	.global	tail
	.type	tail, %function
tail:
.LFB23:
	.cfi_startproc
	stp	x29, x30, [sp, -32]!
	.cfi_def_cfa_offset 32
	.cfi_offset 29, -32
	.cfi_offset 30, -24
	mov	x29, sp
	str	w0, [sp, 28]
	ldr	w0, [sp, 28]
	add	w0, w0, 1
	bl	external_fn
	ldp	x29, x30, [sp], 32
	.cfi_restore 30
	.cfi_restore 29
	.cfi_def_cfa_offset 0
	ret
	.cfi_endproc
.LFE23:
	.size	tail, .-tail
	.section	.text.init,"ax",@progbits
	.align	2
	.type	init, %function
init:
.LFB24:
	.cfi_startproc
	adrp	x0, bss_counter
	add	x0, x0, :lo12:bss_counter
	mov	w1, 5
	str	w1, [x0]
	adrp	x0, global_value
	add	x1, x0, :lo12:global_value
	adrp	x0, table
	add	x0, x0, :lo12:table
	str	x1, [x0, 56]
	nop
	ret
	.cfi_endproc
.LFE24:
	.size	init, .-init
	.section	.init_array,"aw"
	.align	3
	.xword	init
	.ident	"GCC: (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0"
	.section	.note.GNU-stack,"",@progbits
