import { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ModelAliasInput } from '@/components/concurrency/ModelAliasInput';

function Harness({ suggestions = ['core', 'wind'] }: { suggestions?: string[] }) {
  const [value, setValue] = useState('');
  return (
    <ModelAliasInput
      value={value}
      onChange={setValue}
      suggestions={suggestions}
      placeholder="Model alias"
      ariaLabel="Model alias"
    />
  );
}

function ModalHarness({ suggestions = ['core', 'wind'] }: { suggestions?: string[] }) {
  const [value, setValue] = useState('');
  return (
    <div data-testid="modal-boundary" style={{ overflowY: 'auto' }}>
      <ModelAliasInput
        value={value}
        onChange={setValue}
        suggestions={suggestions}
        placeholder="Model alias"
        ariaLabel="Model alias"
      />
    </div>
  );
}

function rectAt(left: number, right: number, top: number, bottom: number): DOMRect {
  return {
    x: left,
    y: top,
    width: right - left,
    height: bottom - top,
    top,
    right,
    bottom,
    left,
    toJSON: () => ({}),
  } as DOMRect;
}

function rect(top: number, bottom: number): DOMRect {
  return rectAt(20, 220, top, bottom);
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('ModelAliasInput dropdown positioning', () => {
  it('opens downward when there is enough space below the input', async () => {
    render(<Harness />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(listbox.parentElement).toBe(document.body);
    expect(listbox).toHaveStyle({ position: 'fixed', top: '140px', maxHeight: '66px' });
    expect(listbox.style.bottom).toBe('');
    expect(listbox.style.left).toBe('20px');
    expect(listbox.style.width).toBe('200px');
    expect(listbox.style.boxShadow).toBe('0 8px 12px -8px rgba(0, 0, 0, 0.35), 0 2px 4px -4px rgba(0, 0, 0, 0.2)');
  });

  it('opens upward when there is not enough space below', async () => {
    render(<Harness />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(700, 736));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(listbox.parentElement).toBe(document.body);
    expect(listbox).toHaveStyle({ position: 'fixed', bottom: '72px', maxHeight: '66px' });
    expect(listbox.style.top).toBe('');
    expect(listbox.style.boxShadow).toBe('0 -8px 12px -8px rgba(0, 0, 0, 0.35), 0 -2px 4px -4px rgba(0, 0, 0, 0.2)');
  });

  it('clamps position and height to the nearest scrollable modal boundary', async () => {
    render(<ModalHarness suggestions={['a', 'b', 'c', 'd']} />);
    const input = screen.getByLabelText('Model alias');
    const modal = screen.getByTestId('modal-boundary');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rectAt(20, 220, 150, 186));
    vi.spyOn(modal, 'getBoundingClientRect').mockReturnValue(rectAt(10, 210, 100, 200));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(listbox.style.left).toBe('18px');
    expect(listbox.style.width).toBe('184px');
    expect(listbox.style.maxHeight).toBe('38px');
    expect(listbox.style.top).toBe('');
    expect(listbox.style.bottom).toBe(`${window.innerHeight - 150 + 4}px`);
  });

  it('clamps width and left position to the viewport', async () => {
    render(<Harness />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rectAt(900, 1100, 100, 136));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(listbox.style.width).toBe('200px');
    expect(listbox.style.left).toBe(`${window.innerWidth - 8 - 200}px`);

    fireEvent.blur(input);
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rectAt(20, 1220, 100, 136));
    fireEvent.click(input);

    const wideListbox = await screen.findByRole('listbox');
    expect(wideListbox.style.width).toBe(`${window.innerWidth - 16}px`);
    expect(wideListbox.style.left).toBe('8px');
  });

  it('keeps opening downward when below space is larger even if both sides are cramped', async () => {
    render(<ModalHarness />);
    const input = screen.getByLabelText('Model alias');
    const modal = screen.getByTestId('modal-boundary');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rectAt(20, 220, 4, 40));
    vi.spyOn(modal, 'getBoundingClientRect').mockReturnValue(rectAt(0, 1024, 0, 100));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(listbox.style.top).toBe('44px');
    expect(listbox.style.maxHeight).toBe('48px');
    expect(listbox.style.bottom).toBe('');
  });

  it('caps the dropdown at six visible options and makes it scrollable', async () => {
    render(<Harness suggestions={['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']} />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(listbox).toHaveStyle({ maxHeight: '194px' });
    expect(listbox).toHaveClass('overflow-y-auto');
    expect(screen.getAllByRole('option')).toHaveLength(8);
  });
});

describe('ModelAliasInput suggestions and interaction', () => {
  it('deduplicates and sorts suggestions', async () => {
    render(<Harness suggestions={['wind', 'core', 'wind', 'beta']} />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));

    fireEvent.click(input);

    const listbox = await screen.findByRole('listbox');
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['beta', 'core', 'wind']);
    expect(listbox).toBeInTheDocument();
  });

  it('navigates suggestions with the keyboard and selects the active option', async () => {
    render(<Harness suggestions={['wind', 'core', 'beta']} />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));
    fireEvent.focus(input);

    const listbox = await screen.findByRole('listbox');
    expect(input).not.toHaveAttribute('aria-activedescendant');

    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-0`);
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-1`);
    fireEvent.keyDown(input, { key: 'End' });
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-2`);
    fireEvent.keyDown(input, { key: 'ArrowUp' });
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-1`);
    fireEvent.keyDown(input, { key: 'Home' });
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-0`);

    fireEvent.keyDown(input, { key: 'Enter' });
    expect(input).toHaveValue('beta');
    expect(screen.queryByRole('listbox')).toBeNull();
    expect(input).not.toHaveAttribute('aria-activedescendant');
  });

  it('opens with ArrowDown or ArrowUp when closed and wraps with the arrow keys', async () => {
    render(<Harness suggestions={['wind', 'core', 'beta']} />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));

    fireEvent.keyDown(input, { key: 'ArrowUp' });
    const listbox = await screen.findByRole('listbox');
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-2`);

    fireEvent.keyDown(input, { key: 'ArrowDown' });
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-0`);
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).toBeNull();

    fireEvent.keyDown(input, { key: 'ArrowUp' });
    await screen.findByRole('listbox');
    expect(input).toHaveAttribute('aria-activedescendant', `${listbox.id}-option-2`);
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(input).toHaveValue('wind');
  });

  it('closes on outside scroll, resize, blur, and Escape but stays open on internal list scroll', async () => {
    render(<Harness suggestions={['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']} />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));

    const open = async () => {
      fireEvent.click(input);
      return screen.findByRole('listbox');
    };

    const listbox = await open();
    fireEvent.scroll(listbox);
    expect(screen.getByRole('listbox')).toBeInTheDocument();

    fireEvent.scroll(window);
    expect(screen.queryByRole('listbox')).toBeNull();

    await open();
    fireEvent(window, new Event('resize'));
    expect(screen.queryByRole('listbox')).toBeNull();

    await open();
    fireEvent.blur(input);
    expect(screen.queryByRole('listbox')).toBeNull();

    await open();
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).toBeNull();
  });

  it('removes its window listeners when unmounted while open', async () => {
    const addSpy = vi.spyOn(window, 'addEventListener');
    const removeSpy = vi.spyOn(window, 'removeEventListener');
    const { unmount } = render(<Harness />);
    const input = screen.getByLabelText('Model alias');
    vi.spyOn(input, 'getBoundingClientRect').mockReturnValue(rect(100, 136));

    fireEvent.click(input);
    await screen.findByRole('listbox');

    const resizeCall = addSpy.mock.calls.find(([type]) => type === 'resize');
    const scrollCall = addSpy.mock.calls.find(([type]) => type === 'scroll');
    expect(resizeCall).toBeDefined();
    expect(scrollCall).toBeDefined();

    unmount();
    expect(removeSpy).toHaveBeenCalledWith('resize', resizeCall?.[1]);
    expect(removeSpy).toHaveBeenCalledWith('scroll', scrollCall?.[1], true);
  });
});
